import torch
import torch_geometric
import data as _data
from torch_geometric.utils import scatter
from separators import SEPA_LIST
from data import ROW_DIM, COL_DIM


# https://pytorch-geometric.readthedocs.io/en/latest/modules/nn.html#torch_geometric.nn.conv.message_passing.MessagePassing
class BipartiteGraphConvolution(torch_geometric.nn.MessagePassing):
    """
    The bipartite graph convolution is already provided by pytorch geometric and we merely need
    to provide the exact form of the messages being passed.
    """
    def __init__(self, edge_dim):
        super().__init__('add')
        emb_size = 64
        self.edge_dim = edge_dim

        self.feature_module_left = torch.nn.Sequential(
            torch.nn.Linear(emb_size, emb_size)
        )
        self.feature_module_edge = torch.nn.Sequential(
            torch.nn.Linear(edge_dim, emb_size, bias=False)
        )
        self.feature_module_right = torch.nn.Sequential(
            torch.nn.Linear(emb_size, emb_size, bias=False)
        )
        self.feature_module_final = torch.nn.Sequential(
            torch.nn.LayerNorm(emb_size),
            torch.nn.ReLU(),
            torch.nn.Linear(emb_size, emb_size)
        )

        self.post_conv_module = torch.nn.Sequential(
            torch.nn.LayerNorm(emb_size)
        )

        # output_layers
        self.output_module = torch.nn.Sequential(
            torch.nn.Linear(2*emb_size, emb_size),
            torch.nn.ReLU(),
            torch.nn.Linear(emb_size, emb_size),
        )

    def forward(self, left_features, edge_indices, edge_features, right_features):
        """
        This method sends the messages, computed in the message method.
        """
        output = self.propagate(edge_indices, size=(left_features.shape[0], right_features.shape[0]),
                                node_features=(left_features, right_features), edge_features=edge_features)
        return self.output_module(torch.cat([self.post_conv_module(output), right_features], dim=-1))

    def message(self, node_features_i, node_features_j, edge_features):

        output = self.feature_module_final(self.feature_module_left(node_features_i)
                                           + self.feature_module_edge(edge_features)
                                           + self.feature_module_right(node_features_j))
        return output

class FeatureExtractor(torch.nn.Module):
    emb_size = 64
    edge_dim_rowcols = 2
    edge_dim_separows = 1
    row_dim = ROW_DIM
    col_dim = COL_DIM
    num_sepa = len(SEPA_LIST)  # 10
    sepa_dim = len(SEPA_LIST)+7
    edge_dim_sepacols = 1

    def __init__(self, embedding_dim):
        super().__init__()
        # ROW EMBEDDING
        # self.emb_size = embedding_dim
        self.row_embedding_norm = torch.nn.BatchNorm1d(self.row_dim)
        self.row_embedding = torch.nn.Sequential(
            # torch.nn.BatchNorm1d(self.row_dim),
            # torch.nn.LayerNorm(self.row_dim),
            torch.nn.Linear(self.row_dim, self.emb_size),
            torch.nn.ReLU(),
            torch.nn.Linear(self.emb_size, self.emb_size),
            torch.nn.ReLU(),
        )

        self.sepa_embedding = torch.nn.Sequential(
            torch.nn.LayerNorm(self.sepa_dim),
            torch.nn.Linear(self.sepa_dim, self.emb_size),
            torch.nn.ReLU(),
            torch.nn.Linear(self.emb_size, self.emb_size),
            torch.nn.ReLU(),
        )

        # EDGE EMBEDDING
        self.edge_norm_sepacols = torch.nn.Sequential(
            torch.nn.BatchNorm1d(self.edge_dim_sepacols),
        )

        self.edge_norm_rowcols = torch.nn.Sequential(
            torch.nn.BatchNorm1d(self.edge_dim_rowcols),
        )

        self.edge_norm_separows = torch.nn.Sequential(
            torch.nn.BatchNorm1d(self.edge_dim_separows),
        )

        # colIABLE EMBEDDING
        self.col_embedding = torch.nn.Sequential(
            torch.nn.BatchNorm1d(self.col_dim),
            torch.nn.Linear(self.col_dim, self.emb_size),
            torch.nn.ReLU(),
            torch.nn.Linear(self.emb_size, self.emb_size),
            torch.nn.ReLU(),
        )

        self.conv_col_to_row = BipartiteGraphConvolution(edge_dim=2)
        self.conv_row_to_col = BipartiteGraphConvolution(edge_dim=2)

        self.conv_sepa_to_col = BipartiteGraphConvolution(edge_dim=1)
        self.conv_col_to_sepa = BipartiteGraphConvolution(edge_dim=1)

        self.conv_sepa_to_row = BipartiteGraphConvolution(edge_dim=1)
        self.conv_row_to_sepa = BipartiteGraphConvolution(edge_dim=1)

        self.transformer_conv = torch_geometric.nn.conv.TransformerConv(
            in_channels = self.emb_size,
            out_channels = self.emb_size // 4,
            heads=4,
            concat=True,
            dropout=0.1,
            edge_dim=1,
        )

        self.sepa_output_embed_module = torch.nn.Sequential(
            torch.nn.Linear(2*self.emb_size+self.sepa_dim, self.emb_size),
            torch.nn.ReLU(),
        )
        
        self.row_output_embed_module = torch.nn.Sequential(
            torch.nn.Linear(self.emb_size, self.emb_size),
            torch.nn.ReLU(),
        )
        
        self.output_module = torch.nn.Sequential(
            torch.nn.Linear(self.emb_size*3+2, self.emb_size),  # self.emb_size = 64
            torch.nn.ReLU(),
            torch.nn.Linear(self.emb_size, self.emb_size),
            torch.nn.Sigmoid(),
        )

    def get_device(self):
        return self.row_embedding[0].weight.device

    def load_grad_dict(self, grad_dict):
        state_dict = self.state_dict()
        assert isinstance(grad_dict, type(state_dict))

        for (name, param) in self.named_parameters():
            if name in grad_dict:

                grad = grad_dict[name]
                param.grad = grad
            else:
                param.grad = torch.zeros_like(param.data)

    def forward(
            self,
            inp,
        ):
        device = self.get_device()
        x_all = inp.x_all.to(device)  # degeneracy, varconsratio
        if inp.first_graph == True:
            x_rows = inp.x_rows.to(device)
        else:
            x_rows = inp.x_cuts.to(device) # treat added cuts as rows after the first graph
        x_cols = inp.x_cols.to(device)
        x_sepas = inp.x_sepas.to(device)

        if inp.first_graph == True:
            edge_index_rowcols = inp.edge_index_rowcols.to(device)  # row ix is top, col ix is bottom
            edge_vals_rowcols = inp.edge_vals_rowcols.to(device)  # currently fully connected, all 1 weight
            edge_index_sepa_rows = inp.edge_index_sepa_rows.to(device)  # sepa ix is top, row ix is bottom
            edge_vals_sepa_rows = inp.edge_vals_sepa_rows.to(device)  # currently fully connected, all 1 weight

        else:
            edge_index_rowcols = inp.edge_index_cutcols.to(device)
            edge_vals_rowcols = inp.edge_vals_cutcols.to(device)
            edge_index_sepa_rows = inp.edge_index_sepa_cuts.to(device)
            edge_vals_sepa_rows = inp.edge_vals_sepa_cuts.to(device)

        edge_index_sepa_cols = inp.edge_index_sepa_cols.to(device)  # sepa ix is top, col ix is bottom
        edge_vals_sepa_cols = inp.edge_vals_sepa_cols.to(device)  # currently fully connected, all 1 weight
       
        edge_index_sepa_self = inp.edge_index_sepa_self.to(device)  # sepa and sepa self edge
        edge_vals_sepa_self = inp.edge_vals_sepa_self.to(device)  # currently fully connected, all 1 weight

        if hasattr(inp, 'x_sepas_batch'):
            x_sepas_batch = inp.x_sepas_batch.to(device)
            batch_size = inp.num_graphs
        else:
            x_sepas_batch = torch.zeros(x_sepas.shape[0], dtype=torch.long).to(device)
            batch_size = 1
        
        if hasattr(inp, 'x_cols_batch'):
            x_cols_batch = inp.x_cols_batch.to(device)
            batch_size = inp.num_graphs
        else:
            x_cols_batch = torch.zeros(x_cols.shape[0], dtype=torch.long).to(device)
            batch_size = 1

        if hasattr(inp, 'x_rows_batch'):
            if inp.first_graph == True:
                x_rows_batch = inp.x_rows_batch.to(device)
            else:
                x_rows_batch = inp.x_cuts_batch.to(device)
        else:
            x_rows_batch = torch.zeros(x_rows.shape[0], dtype=torch.long).to(device)

        r_edge_index_sepa_cols = torch.stack([edge_index_sepa_cols[1], edge_index_sepa_cols[0]], dim=0)
        r_edge_index_sepa_rows = torch.stack([edge_index_sepa_rows[1], edge_index_sepa_rows[0]], dim=0)
        r_edge_index_rowcols = torch.stack([edge_index_rowcols[1], edge_index_rowcols[0]], dim=0)

        # First step: linear embedding layers to a common dimension (64)
        assert x_rows.shape[-1] == self.row_dim
        assert x_cols.shape[-1] == self.col_dim
        assert x_sepas.shape[-1] == self.sepa_dim
        
        if x_rows.shape[0] > 1:
            row_embd = self.row_embedding_norm(x_rows)
        else:
            row_embd = x_rows
        row_embd = self.row_embedding(row_embd)

        sepa_embd = self.sepa_embedding(x_sepas)

        col_embd = self.col_embedding(x_cols)

        edge_embd_sepas_cols = self.edge_norm_sepacols(edge_vals_sepa_cols)
        edge_embd_sepa_rows = self.edge_norm_separows(edge_vals_sepa_rows)
        if edge_vals_rowcols.shape[0] > 1:
            edge_embd_rowcols = self.edge_norm_rowcols(edge_vals_rowcols)
        else:
            edge_embd_rowcols = edge_vals_rowcols
        row_embd = self.conv_col_to_row(col_embd, r_edge_index_rowcols, edge_embd_rowcols, row_embd)
        col_embd = self.conv_row_to_col(row_embd, edge_index_rowcols, edge_embd_rowcols, col_embd)

        # without self.conv_sepa_to_col?
        col_embd = self.conv_sepa_to_col(sepa_embd, edge_index_sepa_cols, edge_embd_sepas_cols, col_embd)
        sepa_embd = self.conv_col_to_sepa(col_embd, r_edge_index_sepa_cols, edge_embd_sepas_cols, sepa_embd)

        row_embd = self.conv_sepa_to_row(sepa_embd, edge_index_sepa_rows, edge_embd_sepa_rows, row_embd)
        sepa_embd = self.conv_row_to_sepa(row_embd, r_edge_index_sepa_rows, edge_embd_sepa_rows, sepa_embd)

        sepa_att = self.transformer_conv(sepa_embd, edge_index_sepa_self, edge_vals_sepa_self)

        sepa_att = self.sepa_output_embed_module(torch.cat([sepa_embd, sepa_att, x_sepas], dim=-1))  # nodes * feature
        row_att = self.row_output_embed_module(row_embd)  # nodes * feature
        output = torch.cat([torch_geometric.nn.global_add_pool(sepa_att, x_sepas_batch, size=batch_size),
            torch_geometric.nn.global_add_pool(row_att, x_rows_batch, size=batch_size),
            torch_geometric.nn.global_add_pool(col_embd, x_cols_batch, size=batch_size),
            x_all.unsqueeze(0)],
            dim=-1
        )
        
        # getLPDualDegeneracy
        # import ipdb
        # ipdb.set_trace()

        output = self.output_module(output)  # n_batch * n_cuts

        if len(output.shape) == 2:
            output = output.unsqueeze(1)
        
        if len(sepa_att.shape) == 2:
            sepa_att = sepa_att.unsqueeze(0)

        return torch.cat([output, sepa_att], dim=1)

# device = self.get_device()
# output_module0 = torch.nn.Sequential(
#             torch.nn.Linear(self.emb_size*3+2, self.emb_size),  # self.emb_size = 64
#             torch.nn.ReLU()).to(device)
# output_p0 =  output_module0(output)

# output_module1 = torch.nn.Sequential(
#             torch.nn.Linear(self.emb_size, self.emb_size),
#             torch.nn.Sigmoid()).to(device)
# output_p1 =  output_module1(output_p0)

# for name,parameters in self.output_module.named_parameters():
#     print(name,':',parameters)


