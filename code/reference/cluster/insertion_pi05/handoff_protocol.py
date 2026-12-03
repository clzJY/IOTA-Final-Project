"""Pure safety checks for completion-triggered full PPO-chain migration."""
from pathlib import PurePosixPath


def project_relative(path):
    marker='/IOTA-RL-Final/'
    if marker not in str(path):
        raise ValueError('path is outside project namespace')
    relative=str(path).split(marker,1)[1]
    if not relative or '..' in PurePosixPath(relative).parts or relative.startswith('/'):
        raise ValueError('unsafe relative project path')
    return relative


def target_released(packet):
    return (packet.get('phase')=='COMPLETE' and packet.get('iterations')==2000
        and packet.get('development_complete') is True
        and packet.get('methods')=={'25':100,'50':100,'uniform':100,'ppo':100}
        and packet.get('final_head_sha_pass') is True
        and packet.get('old_processes_exited') is True
        and packet.get('owned_gpus_free') is True)


def validate_transfer(manifest, ready):
    if manifest['ready_token']!=ready['ready_token'] or manifest['target_role']!=ready['target_role']:
        raise ValueError('receiver readiness token/role mismatch')
    if manifest['source_role']!='251' or manifest['seed']!=37 or manifest['job_name']!='cloud251_seed37':
        raise ValueError('authorized source chain')
    if manifest['pause_status']!='PAUSED_AT_CHECKPOINT' or manifest['source_processes_exited'] is not True:
        raise ValueError('source must be saved and quiescent')
    if manifest['saved_rounds']!=manifest['parent_iteration']+1 or manifest['parent_iteration']<ready['probe_iteration']:
        raise ValueError('monotonic complete parent boundary')
    if not project_relative(manifest['parent_path']).startswith('runs/pi05-visual-v23/seed37/'):
        raise ValueError('source checkpoint namespace')
    if manifest['source_checkpoint_sha_pass'] is not True or len(manifest['parent_sha256'])!=64:
        raise ValueError('complete source checkpoint SHA')
    return True
