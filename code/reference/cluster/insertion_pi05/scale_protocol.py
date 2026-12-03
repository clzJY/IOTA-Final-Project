"""Pure continuation contract for the authorized 200 -> 2000 horizon study."""
import copy

PARENT = 200
TARGET = 2000
EPISODES = 64
STREAM_START = 4100000
STREAM_END = STREAM_START + (TARGET-PARENT)*EPISODES - 1
MILESTONES = (500, 1000, 2000)
EXTRA = {'continuation_version', 'continuation_parent_sha256',
         'continuation_parent_iterations', 'continuation_training_conditions'}


def continuation(old, desired, iteration, checkpoint_sha):
    """Validate either the immutable parent or a same-stage recovery checkpoint."""
    if desired['iterations'] != TARGET or desired['episodes_per_iteration'] != EPISODES:
        raise ValueError('outside authorized continuation budget')
    def scientific(x):
        return {k:v for k,v in x.items() if k not in EXTRA | {'iterations'}}
    if scientific(old) != scientific(desired):
        raise ValueError('continuation changed scientific settings or base identity')
    stream = [STREAM_START, STREAM_END]
    if 'continuation_version' in old:
        if (old['iterations'] != TARGET or old['continuation_version'] != 21
                or old['continuation_parent_iterations'] != PARENT
                or old['continuation_training_conditions'] != stream
                or not PARENT <= iteration < TARGET):
            raise ValueError('same-stage recovery contract')
        return copy.deepcopy(old)
    if old['iterations'] != PARENT or iteration != PARENT-1:
        raise ValueError('requires completed round200 parent')
    return {**copy.deepcopy(desired), 'continuation_version':21,
            'continuation_parent_sha256':checkpoint_sha,
            'continuation_parent_iterations':PARENT,
            'continuation_training_conditions':stream}


def conditions(iteration, count=EPISODES):
    if not PARENT <= iteration < TARGET or count != EPISODES:
        raise ValueError('outside continuation reset stream')
    begin = STREAM_START + (iteration-PARENT)*count
    return list(range(begin, begin+count))
