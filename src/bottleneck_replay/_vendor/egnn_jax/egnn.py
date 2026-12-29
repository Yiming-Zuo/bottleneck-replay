from typing import Any, Callable, Optional, Tuple
import haiku as hk
import jax
import jax.numpy as jnp
import jraph
from haiku.initializers import UniformScaling
from jax.tree_util import Partial
from .utils import LinearXav, MLPXav

class EGNNLayer(hk.Module):

    def __init__(self, layer_num: int, hidden_size: int, output_size: int, blocks: int=1, act_fn: Callable=jax.nn.silu, pos_aggregate_fn: Optional[Callable]=jraph.segment_sum, msg_aggregate_fn: Optional[Callable]=jraph.segment_mean, residual: bool=True, attention: bool=False, normalize: bool=False, tanh: bool=False, dt: float=0.001, eps: float=1e-08):
        super().__init__(f'layer_{layer_num}')
        self._edge_mlp = MLPXav([hidden_size] * blocks + [hidden_size], activation=act_fn, activate_final=True)
        self._node_mlp = MLPXav([hidden_size] * blocks + [output_size], activation=act_fn, activate_final=False)
        net = [LinearXav(hidden_size), act_fn]
        net += [LinearXav(1, with_bias=False, w_init=UniformScaling(dt))]
        if tanh:
            net.append(jax.nn.tanh)
        self._pos_correction_mlp = hk.Sequential(net)
        self._attention_mlp = None
        if attention:
            self._attention_mlp = hk.Sequential([LinearXav(hidden_size), jax.nn.sigmoid])
        self.pos_aggregate_fn = pos_aggregate_fn
        self.msg_aggregate_fn = msg_aggregate_fn
        self._residual = residual
        self._normalize = normalize
        self._eps = eps

    def _pos_update(self, pos: jnp.ndarray, graph: jraph.GraphsTuple, coord_diff: jnp.ndarray) -> jnp.ndarray:
        trans = coord_diff * self._pos_correction_mlp(graph.edges)
        norm_sq = jnp.sum(trans ** 2, axis=-1, keepdims=True)
        trans = trans * (100 / jnp.sqrt(jnp.maximum(norm_sq, 100 ** 2)))
        return self.pos_aggregate_fn(trans, graph.senders, num_segments=pos.shape[0])

    def _message(self, radial: jnp.ndarray, edge_attribute: jnp.ndarray, edge_features: Any, incoming: jnp.ndarray, outgoing: jnp.ndarray, globals_: Any) -> jnp.ndarray:
        _ = edge_features
        _ = globals_
        msg = jnp.concatenate([incoming, outgoing, radial], axis=-1)
        if edge_attribute is not None:
            msg = jnp.concatenate([msg, edge_attribute], axis=-1)
        msg = self._edge_mlp(msg)
        if self._attention_mlp:
            att = self._attention_mlp(msg)
            msg = msg * att
        return msg

    def _update(self, node_attribute: jnp.ndarray, nodes: jnp.ndarray, senders: Any, msg: jnp.ndarray, globals_: Any) -> jnp.ndarray:
        _ = senders
        _ = globals_
        x = jnp.concatenate([nodes, msg], axis=-1)
        if node_attribute is not None:
            x = jnp.concatenate([x, node_attribute], axis=-1)
        x = self._node_mlp(x)
        if self._residual:
            x = nodes + x
        return x

    def _coord2radial(self, graph: jraph.GraphsTuple, coord: jnp.array) -> Tuple[jnp.array, jnp.array]:
        coord_diff = coord[graph.senders] - coord[graph.receivers]
        radial = jnp.sum(coord_diff ** 2, 1)[:, jnp.newaxis]
        if self._normalize:
            norm = jnp.sqrt(radial)
            coord_diff = coord_diff / (norm + self._eps)
        return (radial, coord_diff)

    def __call__(self, graph: jraph.GraphsTuple, pos: jnp.ndarray, edge_attribute: Optional[jnp.ndarray]=None, node_attribute: Optional[jnp.ndarray]=None) -> Tuple[jraph.GraphsTuple, jnp.ndarray]:
        radial, coord_diff = self._coord2radial(graph, pos)
        graph = jraph.GraphNetwork(update_edge_fn=Partial(self._message, radial, edge_attribute), update_node_fn=Partial(self._update, node_attribute), aggregate_edges_for_nodes_fn=self.msg_aggregate_fn)(graph)
        pos = pos + self._pos_update(pos, graph, coord_diff)
        return (graph, pos)

class EGNN(hk.Module):

    def __init__(self, hidden_size: int, output_size: int, act_fn: Callable=jax.nn.silu, num_layers: int=4, residual: bool=True, attention: bool=False, normalize: bool=False, tanh: bool=False):
        super().__init__()
        self._hidden_size = hidden_size
        self._output_size = output_size
        self._act_fn = act_fn
        self._num_layers = num_layers
        self._residual = residual
        self._attention = attention
        self._normalize = normalize
        self._tanh = tanh

    def __call__(self, graph: jraph.GraphsTuple, pos: jnp.ndarray, edge_attribute: Optional[jnp.ndarray]=None, node_attribute: Optional[jnp.ndarray]=None) -> Tuple[jnp.ndarray, jnp.ndarray]:
        h = LinearXav(self._hidden_size, name='embedding')(graph.nodes)
        graph = graph._replace(nodes=h)
        for n in range(self._num_layers):
            graph, pos = EGNNLayer(layer_num=n, hidden_size=self._hidden_size, output_size=self._hidden_size, act_fn=self._act_fn, residual=self._residual, attention=self._attention, normalize=self._normalize, tanh=self._tanh)(graph, pos, edge_attribute=edge_attribute, node_attribute=node_attribute)
        h = LinearXav(self._output_size, name='readout')(graph.nodes)
        return (h, pos)
