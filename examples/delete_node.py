import torch
import torch_structure as ts
import matplotlib.pyplot as plt

node_attrs = {"coords": torch.empty((0, 3), dtype=torch.float)}
edge_attrs = {"force": torch.empty((0, 1), dtype=torch.float)}

data = ts.data.StructData(node_attrs=node_attrs, edge_attrs=edge_attrs)

n = 10  
m = 5   

rotational_pattern_n = data.create_rotational_pattern(n)

data.add_patterns({"rotational_pattern": rotational_pattern_n})


data.add_nodes_by_pattern(pattern="rotational_pattern", coords=torch.Tensor([[1,0,0]]))
data.add_nodes_by_pattern(pattern="rotational_pattern", coords=torch.Tensor([[1,0,-1]]))

#rings
data.add_edges_per_expansion_by_pattern(
    src_expansion_ids=torch.Tensor([0,1]),
    dest_expansion_ids=torch.Tensor([0,1]),
    src_expansion_positions=torch.Tensor([0,0]),
    dest_expansion_positions=torch.Tensor([1,1]),
    force=torch.tensor([[2.], [2.]]),
)

mask = torch.zeros(data.num_nodes, dtype=torch.bool)
mask[0] = True
data.delete_nodes(mask)

mask = torch.zeros(data.num_nodes, dtype=torch.bool)
mask[0] = True

data.plot()

plt.show()


data.set_node_attr_by_pattern(attr = "coords", mask = mask, value = torch.Tensor([[1,0,5]]))
data.plot()

plt.show()