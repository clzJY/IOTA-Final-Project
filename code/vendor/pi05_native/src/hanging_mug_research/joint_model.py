"""Single joint pi05: explicit hybrid trainability and synchronous data parallelism."""
from collections import Counter
from typing import NamedTuple
from flax import nnx, serialization, traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi.models import pi0_config, model as model_api
from openpi.training.weight_loaders import CheckpointWeightLoader
from openpi.shared import nnx_utils


def is_action_expert(path):
    p=tuple(map(str,path))
    return p[:2]==('PaliGemma','llm') and any(x.endswith('_1') for x in p)


def parameter_group(path,mode='hybrid'):
    if mode not in ('hybrid','ae_lora'): raise ValueError('unknown trainability mode')
    p=tuple(map(str,path))
    if p[0]=='hmr_memory':return 'projections'
    if p[0] in ('action_in_proj','action_out_proj','time_mlp_in','time_mlp_out'):
        return 'projections'
    if p[:2] != ('PaliGemma','llm'): return 'frozen'
    if is_action_expert(p):
        return 'action_expert' if mode=='hybrid' or any('lora' in x for x in p) else 'frozen'
    if any('lora' in x for x in p): return 'vlm_lora'
    return 'frozen'


def train_filter(mode='hybrid'):
    return nnx.All(nnx.Param,lambda path,value: parameter_group(path,mode)!='frozen')


def config(mode='hybrid'):
    if mode not in ('hybrid','ae_lora'): raise ValueError('unknown trainability mode')
    return pi0_config.Pi0Config(pi05=True,action_horizon=50,action_dim=32,max_token_len=200,
                              paligemma_variant='gemma_2b_lora32',
                              action_expert_variant='gemma_300m_lora' if mode=='ae_lora' else 'gemma_300m')


def load_base(path,seed=20261020,*,mode='hybrid'):
    cfg=config(mode); key=jax.random.key(seed)
    shaped=nnx.eval_shape(cfg.create,key)
    graph,shape_state=nnx.split(shaped)
    pure=shape_state.to_pure_dict()
    loaded=CheckpointWeightLoader(str(path/'params')).load(pure)
    ref=traverse_util.flatten_dict(pure)
    flat=traverse_util.flatten_dict(loaded)
    if set(flat)!=set(ref): raise ValueError('base parameter tree mismatch')
    for p,v in flat.items():
        if isinstance(v,jax.ShapeDtypeStruct) and not any('lora' in str(x) for x in p):
            raise ValueError('missing pretrained parameter: '+str(p))
        if v.shape!=ref[p].shape: raise ValueError('base shape mismatch: '+str(p))
    partial=traverse_util.unflatten_dict({p:v for p,v in flat.items() if not isinstance(v,jax.ShapeDtypeStruct)})

    def initialize(rng,weights):
        model=cfg.create(rng)
        _,state=nnx.split(model)
        state.replace_by_pure_dict(weights)
        if mode=='ae_lora':
            # Match U's INITIAL shared adapters, never its trained parameters.
            # Adding AE adapters can change RNG consumption in model construction.
            common=nnx.state(config('hybrid').create(rng)).flat_state()
            state=nnx.State.from_flat_path((p,common[p] if any('lora' in str(x) for x in p)
                and not is_action_expert(p) else v) for p,v in state.flat_state().items())
        state=nnx_utils.state_map(state,nnx.All(nnx.Param,lambda p,v:'lora_b' in str(p[-1])),
                                 lambda v:v.replace(jnp.zeros_like(v.value)))
        # Frozen AE retains U's FP32 base storage; freezing must not alter precision.
        state=nnx_utils.state_map(state,nnx.All(nnx.Param,
                                 lambda p,v:parameter_group(p,mode)=='frozen' and not is_action_expert(p)),
                                 lambda v:v.replace(v.value.astype(jnp.bfloat16)))
        return state
    state=jax.jit(initialize,donate_argnums=(1,))(key,partial)
    jax.block_until_ready(state)
    return cfg,nnx.merge(graph,state),parameter_report(state,mode)


def parameter_report(state,mode='hybrid',group_fn=None):
    report={}
    for p,v in state.flat_state().items():
        group=group_fn(p) if group_fn is not None else parameter_group(p,mode)
        entry=report.setdefault(group,{'parameters':0,'tensors':0,'dtypes':{}})
        entry['parameters']+=int(np.prod(v.value.shape));entry['tensors']+=1
        dtype=str(v.value.dtype);entry['dtypes'][dtype]=entry['dtypes'].get(dtype,0)+int(np.prod(v.value.shape))
    return report


def loss_elements(model,key,obs,actions,*,train,noise=None,time=None):
    pk,nk,tk=jax.random.split(key,3)
    obs=model_api.preprocess_observation(pk,obs,train=train)
    if noise is None: noise=jax.random.normal(nk,actions.shape)
    if time is None: time=jax.random.beta(tk,1.5,1,actions.shape[:-2])*.999+.001
    x=time[...,None,None]*noise+(1-time[...,None,None])*actions
    target=noise-actions
    prefix,pm,pa=model.embed_prefix(obs)
    suffix,sm,sa,cond=model.embed_suffix(obs,x,time)
    mask=jnp.concatenate([pm,sm],axis=1); ar=jnp.concatenate([pa,sa],axis=0)
    from openpi.models.pi0 import make_attn_mask
    (_,out),_=model.PaliGemma.llm([prefix,suffix],mask=make_attn_mask(mask,ar),
                                  positions=jnp.cumsum(mask,axis=1)-1,adarms_cond=[None,cond])
    velocity=model.action_out_proj(out[:,-model.action_horizon:])
    return jnp.square(velocity-target)


def optimizer(params,recipe):
    mode=recipe.get('trainability','hybrid')
    labels=nnx.State.from_flat_path((p,parameter_group(p,mode)) for p,v in params.flat_state().items())
    mask=nnx.State.from_flat_path((p,not (str(p[-1]) in ('bias','scale') or any('norm' in str(x) for x in p)))
                                  for p,v in params.flat_state().items())
    transforms={}
    schedules={}
    for name,(peak,end) in recipe['learning_rates'].items():
        schedule=optax.warmup_cosine_decay_schedule(peak/(recipe['warmup_steps']+1),peak,
                recipe['warmup_steps'],recipe['optimizer_steps'],end_value=end)
        schedules[name]=schedule
        settings=recipe['adam']
        transforms[name]=optax.adamw(schedule,b1=settings['b1'],b2=settings['b2'],eps=settings['eps'],
                                     weight_decay=settings['weight_decay'],mask=mask)
    return optax.chain(optax.clip_by_global_norm(recipe['adam']['global_clip']),
                        optax.multi_transform(transforms,labels)),schedules


class State(NamedTuple):
    params: object
    opt: object
    step: object
    rng: object


class JointEngine:
    def __init__(self,model,recipe,devices=None):
        self.recipe=recipe
        self.graph,params,frozen=nnx.split(model,train_filter(recipe.get('trainability','hybrid')),...)
        self.frozen=frozen
        self.tx,self.schedules=optimizer(params,recipe)
        self.devices=tuple(devices or jax.local_devices())
        state=State(params,self.tx.init(params),jnp.array(0,jnp.int32),jax.random.PRNGKey(recipe['training_seed']))
        self.state=jax.device_put_replicated(state,self.devices)
        self.update=jax.pmap(self._step,axis_name='data',devices=self.devices,in_axes=(0,None,0,0,0))
        self.evaluate=jax.jit(self._evaluate)

    def _step(self,state,frozen,observations,actions,weights):
        next_rng,key=jax.random.split(state.rng)
        key=jax.random.fold_in(key,jax.lax.axis_index('data'))
        def micro(carry,inputs):
            grad_sum,metrics=carry
            index,obs,act,weight=inputs
            def objective(params):
                model=nnx.merge(self.graph,params,frozen)
                if self.recipe.get('variant') in ('S','M'):
                    from .temporal_models import temporal_loss_elements
                    error=temporal_loss_elements(model,jax.random.fold_in(key,index),obs,act,train=True,
                        variant=self.recipe['variant'],backprop_queries=self.recipe.get('memory_backprop_queries',4))
                else:
                    error=loss_elements(model,jax.random.fold_in(key,index),obs,act,train=True)
                values=jnp.array([error.mean(),error[...,:10].mean(),error[...,10:20].mean(),
                                  error[...,jnp.array([9,19])].mean()])
                objective_loss=(error*weight[...,None]).mean() if self.recipe.get('loss')=='event_temporal_mean32_flow_matching' else values[0]
                values=values.at[0].set(objective_loss)
                return objective_loss,values
            (_,values),grads=jax.value_and_grad(objective,has_aux=True)(state.params)
            return (jax.tree.map(lambda a,b:a+b,grad_sum,grads),metrics+values),None
        acc=actions.shape[0]
        (grads,metrics),_=jax.lax.scan(micro,(jax.tree.map(jnp.zeros_like,state.params),jnp.zeros(4)),
                                               (jnp.arange(acc),observations,actions,weights))
        grads=jax.tree.map(lambda x:jax.lax.pmean(x/acc,'data'),grads)
        metrics=jax.lax.pmean(metrics/acc,'data')
        norm=optax.global_norm(grads)
        updates,opt=self.tx.update(grads,state.opt,state.params)
        params=optax.apply_updates(state.params,updates)
        finite=jnp.all(jnp.isfinite(metrics)) & jnp.isfinite(norm)
        return State(params,opt,state.step+1,next_rng),(metrics,norm,finite)

    def _evaluate(self,params,frozen,key,observation,actions):
        model=nnx.merge(self.graph,params,frozen)
        err=loss_elements(model,key,observation,actions,train=False)
        return jnp.stack([err.mean(),err[...,:10].mean(),err[...,10:20].mean(),err[...,jnp.array([9,19])].mean()])

    def host_state(self): return jax.tree.map(lambda x:x[0],self.state)

    def step(self,observation,actions,weights=None):
        if weights is None: weights=np.ones(actions.shape[:-1],np.float32)
        self.state,info=self.update(self.state,self.frozen,observation,actions,weights)
        return jax.device_get(jax.tree.map(lambda x:x[0],info))

    def snapshot(self):
        leaves,_=jax.tree.flatten(self.host_state())
        return {'schema_version':1,'leaves':[np.asarray(x) for x in jax.device_get(leaves)]}

    def restore(self,payload):
        template,tree=jax.tree.flatten(self.host_state())
        if payload.get('schema_version')!=1 or len(template)!=len(payload['leaves']):
            raise ValueError('checkpoint leaf structure mismatch')
        values=[]
        for original,value in zip(template,payload['leaves']):
            if original.shape!=value.shape or original.dtype!=value.dtype:
                raise ValueError('checkpoint leaf shape/dtype mismatch')
            values.append(jnp.asarray(value))
        state=jax.tree.unflatten(tree,values)
        self.state=jax.device_put_replicated(state,self.devices)

    def current_model(self):
        return nnx.merge(self.graph,self.host_state().params,self.frozen)
