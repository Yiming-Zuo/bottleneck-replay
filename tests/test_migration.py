import pickle
from bottleneck_replay.baselines import pack_checkpoint, unpack_checkpoint
from bottleneck_replay.protocol import Deployment, StreamState

def test_checkpoint_pack_and_unpack():
    deployment = Deployment((0.0, 1.0), (0.1, 0.2), (True,))
    assert unpack_checkpoint(pack_checkpoint(42, deployment)) == (42, deployment)

def test_checkpoint_storage_counts_actual_bytes():
    deployment = Deployment((0.0, 1.0), (0.1, 0.2), (True,))
    checkpoints = {0: pack_checkpoint(42, deployment)}
    state = StreamState(42, {0: deployment}, checkpoints=checkpoints)
    assert state.storage()['checkpoint_bytes'] == len(pickle.dumps(checkpoints, protocol=5))
