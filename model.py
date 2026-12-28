"""
Attention Is All You Need: Build the Transformer From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_token_to_id_vocab
def build_token_to_id_vocab(sentences, specials=('<pad>', '<bos>', '<eos>', '<unk>')):
    # TODO: build a token-to-id dict with specials first, then corpus tokens in first-seen order.
    tokens = {}
    for i,s in enumerate(specials):
        tokens[s] = i
    start = len(specials)
    for s in sentences:
        words = s.split(" ")
        for w in words:
            if w not in tokens:
                tokens[w] = start
                start +=1
    return tokens

# Step 2 - build_id_to_token_vocab
def build_id_to_token_vocab(token_to_id):
    # TODO: build the inverse id-to-token dictionary from token_to_id
    ids = {}
    for v in token_to_id:
        ids[token_to_id[v]] =v

    return ids

# Step 3 - encode_sentence_to_ids
def encode_sentence_to_ids(sentence, token_to_id, unk_token='<unk>'):
    # TODO: convert whitespace tokens of `sentence` to ids via `token_to_id`, using `unk_token`'s id for OOV
    
    res = []
    if sentence == '':
        return res
    
    for w in sentence.split(" "):
        if w in token_to_id.keys():
            res.append(token_to_id[w])
        else:
            res.append(token_to_id[unk_token])
    return res

# Step 4 - decode_ids_to_tokens
def decode_ids_to_tokens(ids, id_to_token):
    # TODO: map each id in ids to its token string via id_to_token and return the list
    res = []
    if ids is None:
        return res
    for i in ids:
        res.append(id_to_token[i])

    return res

# Step 5 - pad_id_sequence
def pad_id_sequence(ids, max_len, pad_id):
    # TODO: return a list of length exactly max_len, padding with pad_id or truncating.
    if max_len <=len(ids):
        return ids[:max_len]
    
    ids.extend([pad_id for i in range(max_len - len(ids))])
    return ids

# Step 6 - stack_padded_sequences_to_batch
import torch

def stack_padded_sequences_to_batch(padded_sequences):
    """Stack a list of equal-length padded id sequences into a 2D LongTensor batch."""
    # TODO: stack padded id sequences into a (B, L) torch.long tensor
    return torch.stack([torch.tensor(t,dtype=torch.long) for t in padded_sequences])

# Step 7 - scale_embeddings_by_sqrt_d_model
import math
import torch

def scale_embeddings_by_sqrt_d_model(embeddings, d_model):
    """Scale a token embedding tensor by sqrt(d_model)."""
    # TODO: rescale embeddings by sqrt(d_model) as in the original Transformer paper
    res = embeddings * math.sqrt(d_model)
    #print(type(res))
    return res

# Step 8 - compute_positional_div_term
import torch
import math
def compute_positional_div_term(d_model):
    # TODO: return a 1D FloatTensor of length d_model // 2 holding the sinusoidal frequency divisors
    

    return torch.exp(torch.arange(0,d_model,2) * (-math.log(10000.0)/d_model))
    #div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
    #return div_term

# Step 9 - build_position_index_column
import torch

def build_position_index_column(max_len):
    """Return a (max_len, 1) float tensor of [0, 1, ..., max_len-1]."""
    # TODO: build a column vector of position indices from 0 to max_len-1
    #print(torch.arange(0,max_len,1,dtype=float).reshape(max_len,1))

    return torch.arange(0.0,max_len,1.0).reshape(max_len,1)

# Step 10 - fill_even_indices_with_sin
import torch

def fill_even_indices_with_sin(pe, position, div_term):
    """Fill even feature indices of pe with sin(position * div_term)."""
    # TODO: write sin(position * div_term) into the even-indexed columns of pe and return it
    pe[:,0::2] = torch.sin(torch.tensor(position * div_term))
    return pe

# Step 11 - fill_odd_indices_with_cos
import torch

def fill_odd_indices_with_cos(pe, position, div_term):
    # TODO: fill the odd-indexed columns of pe with cos(position * div_term)
    pe[:,1::2] = torch.cos(torch.tensor(position * div_term))
    return pe

# Step 12 - build_sinusoidal_positional_encoding
import torch

def build_sinusoidal_positional_encoding(max_len, d_model):
    """Assemble the (max_len, d_model) sinusoidal positional encoding matrix."""
    # TODO: build the (max_len, d_model) sinusoidal positional encoding matrix
    pe = torch.zeros((max_len,d_model))
    div_term = compute_positional_div_term(d_model)
    pos_idx = build_position_index_column(max_len)

    pe = fill_even_indices_with_sin(pe,pos_idx,div_term)
    pe = fill_odd_indices_with_cos(pe,pos_idx,div_term)
    return pe

# Step 13 - add_positional_encoding_to_embeddings
import torch

def add_positional_encoding_to_embeddings(embedded_batch, positional_encoding):
    # TODO: add the first L rows of positional_encoding to embedded_batch and return the sum.
    return embedded_batch + positional_encoding[:embedded_batch.shape[1]]

# Step 14 - build_padding_mask
import torch

def build_padding_mask(token_ids, pad_id):
    """Return a (B, 1, 1, L) bool mask: True where token_ids != pad_id."""
    # TODO: build a boolean mask marking non-pad positions, shaped for broadcasting against attention scores
    return (token_ids != pad_id).unsqueeze(1).unsqueeze(2)

# Step 15 - build_causal_mask
import torch

def build_causal_mask(seq_len):
    """Return a (1, 1, seq_len, seq_len) bool mask, True on and below diagonal."""
    # TODO: build a lower-triangular boolean causal mask of shape (1, 1, seq_len, seq_len)
    a = torch.ones(seq_len,seq_len).triu()
    b = (a == 1)
    return b.T.unsqueeze(0).unsqueeze(1)

# Step 16 - combine_padding_and_causal_masks
import torch

def combine_padding_and_causal_masks(padding_mask, causal_mask):
    # TODO: combine a (B,1,1,L) padding mask with a (1,1,L,L) causal mask into (B,1,L,L).
    #print(padding_mask)
    #print(causal_mask)

    return (causal_mask[:, 0, :, :] & padding_mask)

# Step 17 - compute_raw_attention_scores
import torch

def compute_raw_attention_scores(query, key):
    """Compute raw attention scores Q @ K^T over the last two dimensions."""
    # TODO: matmul query with the transpose of key over the last two axes
    return query @ key.transpose(-1,-2)

# Step 18 - scale_attention_scores
import torch
import math

def scale_attention_scores(scores, d_k):
    # TODO: divide raw attention scores by sqrt(d_k) to stabilize softmax inputs
    return scores / math.sqrt(d_k)

# Step 19 - mask_attention_scores_with_neg_inf
import torch

def mask_attention_scores_with_neg_inf(scores, mask):
    """Set entries of scores where mask is False to -inf."""
    # TODO: replace blocked positions of scores with negative infinity
    return scores.masked_fill_(~mask,-torch.inf)

# Step 20 - softmax_attention_weights
import torch

def softmax_attention_weights(masked_scores):
    # TODO: softmax over the last axis, zeroing rows that are entirely -inf
    #sf = torch.nn.functional.softmax()
    softmaxed = torch.nn.functional.softmax(masked_scores,dim=-1)


    return softmaxed.nan_to_num()

# Step 21 - apply_attention_weights_to_values
import torch

def apply_attention_weights_to_values(attention_weights, value):
    """Multiply attention weights by the value matrix to produce context vectors."""
    # TODO: combine attention weights (..., Lq, Lk) with value (..., Lk, d_v)
    return attention_weights @ value

# Step 22 - scaled_dot_product_attention
import torch

def scaled_dot_product_attention(query, key, value, mask=None):
    """Run scaled dot-product attention; return (context, attention_weights)."""
    # TODO: chain raw scores, scale by sqrt(d_k), optionally mask, softmax, then mix values
    raw_attention_scores = compute_raw_attention_scores(query,key)
    att_scores = scale_attention_scores(raw_attention_scores,query.shape[-1])
    if mask is not None:
        att_scores = mask_attention_scores_with_neg_inf(att_scores,mask)
    attention_weights = softmax_attention_weights(att_scores)
    ctx =  apply_attention_weights_to_values(attention_weights,value)
    return ctx,attention_weights

# Step 23 - split_last_dim_into_heads
import torch

def split_last_dim_into_heads(tensor, num_heads):
    # TODO: reshape (B, L, d_model) into (B, L, num_heads, d_model // num_heads)
    
    return torch.reshape(tensor, (tensor.shape[0], tensor.shape[1], num_heads, tensor.shape[-1]//num_heads))

# Step 24 - transpose_heads_before_sequence
import torch

def transpose_heads_before_sequence(split_tensor):
    # TODO: rearrange (B, L, num_heads, d_k) into (B, num_heads, L, d_k).
    return split_tensor.transpose(2,1)

# Step 25 - merge_heads_back_to_model_dim
import torch

def merge_heads_back_to_model_dim(multi_head_tensor):
    # TODO: merge the head axis back into the feature axis to reconstruct d_model
    return multi_head_tensor.transpose(1,2).flatten(2)

# Step 26 - apply_linear_projection
def apply_linear_projection(x, weight, bias):
    # TODO: return x @ weight^T + bias (bias may be None) with shape (..., out_features)
    proj = x @ weight.T
    if bias is not None:
        proj = proj + bias
    return proj

# Step 27 - project_to_query_key_value
def project_to_query_key_value(x, w_q, b_q, w_k, b_k, w_v, b_v):
    # TODO: project x into separate query, key, and value tensors via three linear layers
    q=k=w = None
    q = apply_linear_projection(x,w_q,b_q)
    v = apply_linear_projection(x,w_v,b_v)
    k = apply_linear_projection(x,w_k,b_k)
    return q,k,v

# Step 28 - split_qkv_into_heads
import torch

def split_qkv_into_heads(q, k, v, num_heads):
    # TODO: split each of q, k, v into (B, num_heads, L, d_k) and return as a tuple
    q = split_last_dim_into_heads(q,num_heads)
    q = transpose_heads_before_sequence(q)
    k = split_last_dim_into_heads(k,num_heads)
    k = transpose_heads_before_sequence(k)
    v = split_last_dim_into_heads(v,num_heads)
    v = transpose_heads_before_sequence(v)
    return q,k,v

# Step 29 - multi_head_scaled_dot_product_attention
import torch

def multi_head_scaled_dot_product_attention(q_h, k_h, v_h, mask=None):
    # TODO: run scaled dot-product attention over per-head Q, K, V and return (context, weights)
    return scaled_dot_product_attention(q_h,k_h,v_h,mask)

# Step 30 - merge_heads_and_project_output
import torch

def merge_heads_and_project_output(context, w_o, b_o):
    # TODO: merge the head axis back into d_model and apply the output linear projection.
    x = merge_heads_back_to_model_dim(context)
    return apply_linear_projection(x,w_o,b_o)

# Step 31 - assemble_multi_head_attention_forward
def assemble_multi_head_attention_forward(query, key, value, w_q, w_k, w_v, w_o, num_heads, mask=None):
    # TODO: project Q/K/V, split into heads, run scaled dot-product attention, merge heads, output projection.
    
    query = apply_linear_projection(query,w_q,bias=None)
    key = apply_linear_projection(key,w_k,bias=None)
    value = apply_linear_projection(value,w_v,bias=None)

    q,k,v = split_qkv_into_heads(query,key,value,num_heads)
    
    ctx, weights =  scaled_dot_product_attention(q,k,v,mask)

    return merge_heads_and_project_output(ctx,w_o,b_o=None)

# Step 32 - apply_ffn_first_linear_and_relu
def apply_ffn_first_linear_and_relu(x, w1, b1):
    # TODO: project x by w1, add b1, then apply a ReLU activation.
    relu = torch.nn.ReLU()
    return relu(x @ w1 + b1)

# Step 33 - apply_ffn_second_linear
import torch

def apply_ffn_second_linear(hidden, w2, b2):
    # TODO: project hidden (..., d_ff) back to (..., d_model) via w2 and b2.
    return hidden @ w2 +b2

# Step 34 - position_wise_feed_forward_network
def position_wise_feed_forward_network(x, w1, b1, w2, b2):
    # TODO: compose the two FFN linears with a ReLU in between, returning shape (B, T, d_model).
    x = apply_ffn_first_linear_and_relu(x,w1,b1)
    return apply_ffn_second_linear(x,w2,b2)

# Step 35 - compute_layer_norm_mean_and_variance
import torch

def compute_layer_norm_mean_and_variance(x):
    # TODO: return (mean, variance) reduced over the last dim with shape (..., 1)
    mean = torch.mean(x,dim=-1)
    var = torch.var(x,dim=-1,correction=0)
    return (mean.unsqueeze(-1),var.unsqueeze(-1))

# Step 36 - normalize_and_scale_with_gamma_beta
import torch

def normalize_and_scale_with_gamma_beta(x, gamma, beta, eps=1e-5):
    # TODO: standardize x along the last axis then apply gamma and beta affine transform
    mean,var = compute_layer_norm_mean_and_variance(x)
    return beta + gamma *(x - mean)/torch.sqrt(var + eps)

# Step 37 - apply_residual_add_and_norm
import torch

def apply_residual_add_and_norm(residual_input, sublayer_output, gamma, beta, eps=1e-5):
    # TODO: combine the residual with the sublayer output and layer-normalize the result.
    return normalize_and_scale_with_gamma_beta(
        residual_input + sublayer_output, gamma,beta,eps
    )

# Step 38 - apply_dropout_with_keep_mask
def apply_dropout_with_keep_mask(x, keep_mask, keep_prob):
    # TODO: multiply x by the boolean keep_mask and rescale by 1/keep_prob.
    return (x * keep_mask) / keep_prob

# Step 39 - encoder_layer_self_attention_sublayer
def encoder_layer_self_attention_sublayer(x, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    # TODO: run multi-head self-attention on x and wrap with residual add-and-norm.
    assembled = assemble_multi_head_attention_forward(x,x,x,w_q,w_k,w_v,w_o,num_heads,mask=src_mask)
    #print(assembled)
    #return torch.tensor([1])
    return apply_residual_add_and_norm(x,assembled,gamma,beta)

# Step 40 - encoder_layer_feed_forward_sublayer
def encoder_layer_feed_forward_sublayer(x, w1, b1, w2, b2, gamma, beta):
    # TODO: run the position-wise FFN on x and wrap it with residual add-and-norm.
    o = position_wise_feed_forward_network(
        x,w1,b1,w2,b2
    )
    return apply_residual_add_and_norm(
        x,o,gamma,beta
    )

# Step 41 - assemble_encoder_layer
def assemble_encoder_layer(x, layer_params, num_heads, src_mask):
    # TODO: chain the self-attention sublayer and the feed-forward sublayer using layer_params.
    sas_keys = {
       
     'w_q', 'w_k', 'w_v', 'w_o', 
    }
    ffs_keys = {
        'w1','b1','w2','b2',
    }

    ffs_params = {k: layer_params[k] for k in ffs_keys}
    sas_params = {k: layer_params[k] for k in sas_keys}
    
    res =  encoder_layer_self_attention_sublayer(
        x,
        **sas_params,
        gamma = layer_params['attn_gamma'],
        beta = layer_params['attn_beta'],
        num_heads=num_heads,
        src_mask=src_mask

    )


    return encoder_layer_feed_forward_sublayer(
        res,**ffs_params,
        gamma = layer_params['ffn_gamma'],
        beta = layer_params['ffn_beta'],
        
    )

# Step 42 - stack_encoder_layers
def stack_encoder_layers(x, encoder_layer_params_list, num_heads, src_mask):
    # TODO: sequentially apply each encoder layer to the running hidden state and return the final tensor.
    
    for p in encoder_layer_params_list:
        x = assemble_encoder_layer(x,p,num_heads,src_mask)
    return x

# Step 43 - decoder_layer_masked_self_attention_sublayer
import torch

def decoder_layer_masked_self_attention_sublayer(y, w_q, w_k, w_v, w_o, gamma, beta, num_heads, tgt_mask):
    # TODO: run masked multi-head self-attention on y and wrap with residual add-and-norm.
    out  = assemble_multi_head_attention_forward(
        y,y,y,w_q,w_k,w_v,w_o,num_heads,tgt_mask

    )
    return apply_residual_add_and_norm(
        out,y,gamma,beta
    )

# Step 44 - decoder_layer_cross_attention_sublayer
import torch

def decoder_layer_cross_attention_sublayer(y, encoder_output, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    # TODO: run multi-head cross-attention (Q from y, K/V from encoder_output) and wrap with add-and-norm
    out = assemble_multi_head_attention_forward(
        y,encoder_output,encoder_output,w_q,w_k,w_v,w_o,num_heads
    )
    return apply_residual_add_and_norm(
        y,out,gamma,beta
    )

# Step 45 - decoder_layer_feed_forward_sublayer
import torch

def decoder_layer_feed_forward_sublayer(y, w1, b1, w2, b2, gamma, beta):
    # TODO: run the position-wise FFN on y and wrap it with residual add-and-norm
    out = position_wise_feed_forward_network(
        y,w1,b1,w2,b2
    )
    return apply_residual_add_and_norm(
        out,
        y,
        gamma,
        beta
    )

# Step 46 - assemble_decoder_layer
def assemble_decoder_layer(y, encoder_output, layer_params, num_heads, src_mask, tgt_mask):
    """Run a full decoder layer: masked self-attention, cross-attention, then FFN.

    layer_params keys (all torch tensors):
      masked self-attention : w_q_self, w_k_self, w_v_self, w_o_self, self_gamma, self_beta
      cross-attention       : w_q_cross, w_k_cross, w_v_cross, w_o_cross, cross_gamma, cross_beta
      feed-forward          : w1, b1, w2, b2, ffn_gamma, ffn_beta
    """
    # TODO: chain the three decoder sublayers using params from layer_params.
    masked_self_attention = { "w_q_self", "w_k_self", "w_v_self", 'w_o_self', 'self_gamma', "self_beta"}
    cross_attention =  { "w_q_cross", "w_k_cross", "w_v_cross", "w_o_cross", "cross_gamma", "cross_beta"}
    feed_forward = {"w1", "b1", "w2", "b2", "ffn_gamma", "ffn_beta"}

    m_s_att_vals = {k.replace("_self", "").replace("self_",""):layer_params[k] for k in masked_self_attention }
    cross_att_vals = {k.replace("_cross", "").replace("cross_",""):layer_params[k] for k in cross_attention }
    feed_forward_vals = {k.replace("ffn_", ""): layer_params[k] for k in feed_forward}


    decoded = decoder_layer_masked_self_attention_sublayer(
      y, **m_s_att_vals, num_heads=num_heads, tgt_mask = tgt_mask
    )
    cross = decoder_layer_cross_attention_sublayer(
      decoded,encoder_output,**cross_att_vals,num_heads=num_heads,src_mask=src_mask
    )
    feed_forward = decoder_layer_feed_forward_sublayer(
      cross, **feed_forward_vals
    )
    return feed_forward

# Step 47 - stack_decoder_layers
def stack_decoder_layers(y, encoder_output, decoder_layer_params_list, num_heads, src_mask, tgt_mask):
    # TODO: sequentially apply each decoder layer to the running target hidden state.
    for p in decoder_layer_params_list:
        y = assemble_decoder_layer(y,encoder_output,p,num_heads,src_mask,tgt_mask)
    return y

# Step 48 - apply_final_output_projection
def apply_final_output_projection(decoder_output, output_projection_weight, output_projection_bias=None):
    # TODO: project decoder hidden states (B, T, D) to vocabulary logits (B, T, V).
    
    return apply_linear_projection(decoder_output,output_projection_weight,output_projection_bias)

# Step 49 - tie_output_projection_to_token_embeddings
import torch

def tie_output_projection_to_token_embeddings(token_embedding_weight):
    """Return an output projection weight that shares storage with token_embedding_weight.

    Input shape: (vocab_size, d_model). Output shape: (d_model, vocab_size).
    """
    # TODO: return an output projection weight tied to the token embedding matrix
    return token_embedding_weight.transpose(0,1)

# Step 50 - apply_log_softmax_over_vocab
def apply_log_softmax_over_vocab(logits):
    # TODO: Convert decoder logits (B, T, V) into log probabilities over the vocabulary axis.
    log_softmax= torch.nn.LogSoftmax(dim=-1)
    return log_softmax(logits)

# Step 51 - run_transformer_forward
def run_transformer_forward(src_ids, tgt_ids, model_params, num_heads, pad_id):
    # model_params keys: src_embedding, tgt_embedding, encoder_layers, decoder_layers, output_projection
    # TODO: embed src with src_embedding and tgt with tgt_embedding, add PE, build masks,
    #       run encoder/decoder, project to log probs.
    model_params_keys  = {"src_embedding", "tgt_embedding", "encoder_layers", "decoder_layers" ,        "output_projection"}
    model_params_vals = {k: model_params[k] for k in model_params_keys}
    d_model = model_params_vals["src_embedding"].shape[-1]
    vocab_size = model_params_vals["src_embedding"].shape[0]
    max_len = max(src_ids.shape[1], tgt_ids.shape[1])
    seq_len = max_len
    
    
    
    src_emb = model_params_vals["src_embedding"][src_ids]
    tgt_emb = model_params_vals["tgt_embedding"][tgt_ids]
    
    src_emb = scale_embeddings_by_sqrt_d_model(src_emb, d_model)
    tgt_emb = scale_embeddings_by_sqrt_d_model(tgt_emb, d_model)

    sin_pe = build_sinusoidal_positional_encoding(max_len,d_model)

    src_emb = add_positional_encoding_to_embeddings(src_emb,sin_pe)
    
    tgt_emb = add_positional_encoding_to_embeddings(tgt_emb,sin_pe)

    p_mask = build_padding_mask(src_ids,pad_id)
    c_mask = build_causal_mask(seq_len)

    mask = combine_padding_and_causal_masks(p_mask,c_mask)
    
    
    encoder_output = stack_encoder_layers(src_emb, model_params_vals['encoder_layers'], num_heads,p_mask)
    decoder_output = stack_decoder_layers(tgt_emb, encoder_output,model_params_vals['decoder_layers'], num_heads,p_mask,mask)
    

    logits = apply_final_output_projection(decoder_output,model_params_vals['output_projection'],output_projection_bias=None)
    
    probs = apply_log_softmax_over_vocab(logits)
    return probs

# Step 52 - init_encoder_layer_parameters
import torch
import math

def init_encoder_layer_parameters(d_model, num_heads, d_ff):
    """Return a dict of leaf tensors with requires_grad=True for one encoder layer."""
    # TODO: allocate w_q, w_k, w_v, w_o, w1, b1, w2, b2, attn_gamma, attn_beta, ffn_gamma, ffn_beta.
    encoder_params = {
    "w_q":torch.rand((d_model,d_model),dtype=torch.float32,requires_grad=True),
    "w_k":torch.rand((d_model,d_model),dtype=torch.float32,requires_grad=True),
    "w_v":torch.rand((d_model,d_model),dtype=torch.float32,requires_grad=True), 
    "w_o":torch.rand((d_model,d_model),dtype=torch.float32,requires_grad=True), 
    "w1":torch.rand((d_model,d_ff),dtype=torch.float32,requires_grad=True), 
    "b1":torch.zeros((d_ff),dtype=torch.float32,requires_grad=True), 
    "w2":torch.rand((d_ff,d_model),dtype=torch.float32,requires_grad=True),
    "b2":torch.zeros((d_model),dtype=torch.float32,requires_grad=True),
    "attn_gamma":torch.ones((d_model),dtype=torch.float32,requires_grad=True), 
    "attn_beta":torch.zeros((d_model),dtype=torch.float32,requires_grad=True), 
    "ffn_gamma":torch.ones((d_model),dtype=torch.float32,requires_grad=True), 
    "ffn_beta":torch.zeros((d_model),dtype=torch.float32,requires_grad=True)}
    return encoder_params

# Step 53 - init_decoder_layer_parameters
import torch

def init_decoder_layer_parameters(d_model, num_heads, d_ff):
    # TODO: return a dict of requires_grad tensors for one decoder layer
    
    params = {
        "w_q_self": torch.rand((d_model,d_model),dtype=torch.float32,requires_grad=True),
        "w_k_self" : torch.rand((d_model,d_model),dtype=torch.float32,requires_grad=True),
        "w_v_self" : torch.rand((d_model,d_model),dtype=torch.float32,requires_grad=True), 
        "w_o_self" : torch.rand((d_model,d_model),dtype=torch.float32,requires_grad=True),
        "w_q_cross" : torch.rand((d_model,d_model),dtype=torch.float32,requires_grad=True),
        "w_k_cross" : torch.rand((d_model,d_model),dtype=torch.float32,requires_grad=True),
        "w_v_cross" : torch.rand((d_model,d_model),dtype=torch.float32,requires_grad=True),
        "w_o_cross" : torch.rand((d_model,d_model),dtype=torch.float32,requires_grad=True),
        
        

        "w1":torch.rand((d_model,d_ff),dtype=torch.float32,requires_grad=True), 
        "b1":torch.zeros((d_ff),dtype=torch.float32,requires_grad=True), 
        "w2":torch.rand((d_ff,d_model),dtype=torch.float32,requires_grad=True),
        "b2":torch.zeros((d_model),dtype=torch.float32,requires_grad=True),



        "self_gamma" : torch.ones((d_model),dtype=torch.float32,requires_grad=True), 
        "self_beta" :torch.zeros((d_model),dtype=torch.float32,requires_grad=True), 
        "cross_gamma":torch.ones((d_model),dtype=torch.float32,requires_grad=True), 
        "cross_beta":torch.zeros((d_model),dtype=torch.float32,requires_grad=True), 
        "ffn_gamma":torch.ones((d_model),dtype=torch.float32,requires_grad=True), 
        "ffn_beta":torch.zeros((d_model),dtype=torch.float32,requires_grad=True)


    }



    return params

# Step 54 - init_embedding_and_projection_parameters
import torch

def init_embedding_and_projection_parameters(vocab_size, d_model, tie_weights=True):
    """Allocate src/tgt embeddings and output projection (optionally tied)."""
    # TODO: allocate three (vocab_size, d_model) tensors with requires_grad=True
    
    params = {
        "output_projection":torch.rand((vocab_size,d_model),dtype=torch.float32,requires_grad=True),
        "src_embedding":torch.rand((vocab_size,d_model),dtype=torch.float32,requires_grad=True),
        "tgt_embedding":torch.rand((vocab_size,d_model),dtype=torch.float32,requires_grad=True)
    }
    if tie_weights:
        params["output_projection"] = params["tgt_embedding"]
    
    return params

# Step 55 - collect_model_parameters_into_list
import torch




def collect_model_parameters_into_list(encoder_layer_params, decoder_layer_params, embedding_params):
    # TODO: walk the encoder, decoder, and embedding dicts and return a flat deduped list of tensors
    
    encoder = set([id(v) for params in encoder_layer_params  for v in params.values()])
    encoder_values = [v for params in encoder_layer_params  for v in params.values()]

    decoder = set([id(v) for p in  decoder_layer_params for v in p.values()])
    decoder_values = [v for p in  decoder_layer_params for v in p.values()]

    embedding = set([id(p) for p in  embedding_params.values()])
    embedding_values = [p for p in embedding_params.values()]

    all_ids = encoder.union(decoder).union(embedding)
    
    result = []
    for l in [encoder_values,decoder_values,embedding_values]:
        for v in l:
            if id(v) in all_ids:
                result.append(v)
                all_ids.remove(id(v))

    return result

# Step 56 - shift_targets_right_with_start_token
def shift_targets_right_with_start_token(target_ids, start_token_id):
    # TODO: prepend start_token_id and drop the last column so output shape matches target_ids

    target_ids = torch.roll(target_ids,1,1)
    target_ids[:,:1] = start_token_id
    #print(target_ids)
    return target_ids

# Step 57 - compute_noam_learning_rate
def compute_noam_learning_rate(step, d_model, warmup_steps):
    # TODO: return the Noam warmup learning rate for the given step.
    
    return d_model ** (-1/2) * min(step ** (-1/2), step * warmup_steps ** (-3/2))

# Step 58 - build_uniform_smoothing_distribution
import torch

def build_uniform_smoothing_distribution(shape, vocab_size, epsilon):
    # TODO: return a float tensor of `shape` filled with epsilon / (vocab_size - 2).
    tensor = torch.ones(shape)
    return tensor * (epsilon / (vocab_size-2))

# Step 59 - set_confidence_on_gold_tokens
import torch

def set_confidence_on_gold_tokens(smoothed_distribution, gold_token_ids, confidence):
    """Place confidence mass at gold-token positions of a smoothed target distribution."""
    # TODO: write the confidence value at each gold token id along the vocab axis
    dist = smoothed_distribution.clone()
    #print(gold_token_ids)
    #print(confidence)
    
    gold_token_ids = gold_token_ids.unsqueeze(-1)
    
    #dist = dist.scatter_(dim=-1, index=gold_token_ids, value=confidence)
    
    return dist.scatter_(dim=-1, index=gold_token_ids,value=confidence)

# Step 60 - zero_pad_column_and_pad_token_rows
import torch

def zero_pad_column_and_pad_token_rows(smoothed_distribution, gold_token_ids, pad_id):
    # TODO: zero the pad column and the rows where the gold token equals pad_id
    gold_token_ids = gold_token_ids.long()
    dist = smoothed_distribution
    idx = (gold_token_ids == pad_id).nonzero(as_tuple=True)
    dist[idx] = torch.zeros(dist.shape[-1])

    dist[:,:,pad_id] = 0

    return dist

# Step 61 - compute_label_smoothed_kl_loss
import torch

def compute_label_smoothed_kl_loss(log_probabilities, smoothed_distribution):
    """Return the summed KL loss over all (batch, time, vocab) entries."""
    # TODO: combine log_probabilities with the smoothed target distribution into a scalar loss
    sum =  -1 * torch.sum(log_probabilities * smoothed_distribution)
    
    return torch.abs(sum)

# Step 62 - average_loss_over_non_pad_tokens
import torch

def average_loss_over_non_pad_tokens(total_loss, gold_token_ids, pad_id):
    # TODO: divide total_loss by the count of non-pad tokens in gold_token_ids
    count = torch.sum(torch.where(gold_token_ids != pad_id,1.0,0.0))
    if count == 0:
        return total_loss
    return total_loss/count

# Step 63 - compute_token_accuracy_ignoring_pad
import torch

def compute_token_accuracy_ignoring_pad(log_probabilities, gold_token_ids, pad_id):
    # TODO: argmax over vocab, compare to gold, average over non-pad positions only
    argmax = torch.argmax(log_probabilities,dim=-1)
    non_pad = (gold_token_ids != pad_id)
    mask = (argmax == gold)
    ignored = (non_pad == False) & (mask == False )
    sum_non_pad = torch.sum(non_pad)
    if sum_non_pad == 0:
        return sum_non_pad
    return (torch.sum(mask == non_pad) - torch.sum(ignored))/torch.sum(non_pad)

# Step 64 - initialize_adam_optimizer_state
import torch

def initialize_adam_optimizer_state(parameter_list):
    """Allocate Adam m, v zero buffers and a step counter t=0."""
    # TODO: allocate zero buffers for first and second moments, plus step counter
    params = {
        'm':[torch.zeros_like(t) for t in parameter_list], 
        'v':[torch.zeros_like(t) for t in parameter_list], 
        't':0
    }
    return params

# Step 65 - update_adam_first_moment
import torch

def update_adam_first_moment(m_prev, grad, beta1):
    """Return m_t = beta1 * m_prev + (1 - beta1) * grad."""
    # TODO: apply the Adam first-moment EMA update and return the new tensor
    m_t = beta1 * m_prev + (1-beta1) *grad
    return m_t

# Step 66 - update_adam_second_moment
import torch

def update_adam_second_moment(v_prev, grad, beta2):
    """Return v_t = beta2 * v_prev + (1 - beta2) * grad ** 2."""
    # TODO: apply Adam's EMA update for the second moment of the gradient
    v_t = (beta2 * v_prev) + (1-beta2) * (grad ** 2)
    return v_t

# Step 67 - apply_adam_bias_correction
import torch

def apply_adam_bias_correction(m_t, v_t, beta1, beta2, step):
    """Return bias-corrected (m_hat, v_hat) for Adam at the given step."""
    # TODO: divide each moment by (1 - beta**step) using its respective beta
    m_hat = m_t/(1-(beta1**step))
    v_hat = v_t/(1-(beta2**step))

    return (m_hat,v_hat)

# Step 68 - compute_adam_parameter_update
import torch

def compute_adam_parameter_update(m_hat, v_hat, learning_rate, epsilon):
    """Return delta = learning_rate * m_hat / (sqrt(v_hat) + epsilon); the caller subtracts it."""
    # TODO: compute the Adam step from the bias-corrected moments without tracking gradients
    delta = learning_rate * m_hat / (torch.sqrt(v_hat) + epsilon)
    return delta

# Step 69 - apply_adam_step_to_all_parameters
import torch

def apply_adam_step_to_all_parameters(parameter_list, optimizer_state, learning_rate, beta1=0.9, beta2=0.98, epsilon=1e-9):
    # TODO: increment t, then for each param with a grad update m, v, bias-correct, and subtract delta in place.
    
    optimizer_state['t'] += 1
    
    with torch.no_grad():
        #print(parameter_list.grad)
        for i in range(len(parameter_list)):
            if parameter_list[i].grad is not None: 
                optimizer_state['m'][i] = update_adam_first_moment(optimizer_state['m'][i],parameter_list[i].grad,beta1)
                optimizer_state['v'][i]  =update_adam_second_moment(optimizer_state['v'][i],parameter_list[i].grad,beta2 )
                m_hat,v_hat = apply_adam_bias_correction(optimizer_state['m'][i], optimizer_state['v'][i],beta1,beta2,optimizer_state['t'])
                delta = compute_adam_parameter_update(m_hat,v_hat, learning_rate,epsilon)
            
                parameter_list[i].data -= delta

    return optimizer_state

# Step 70 - zero_all_parameter_gradients
import torch

def zero_all_parameter_gradients(parameter_list):
    """Clear the .grad of every parameter tensor before the next backward pass."""
    # TODO: clear the accumulated gradient on every parameter tensor in the list
    for p in parameter_list:
        p.grad = None

# Step 71 - compute_batch_training_loss
def compute_batch_training_loss(src_batch, tgt_batch, model_params, config):
    """One teacher-forced forward pass -> label-smoothed KL loss averaged over non-pad tokens.

    model_params (read only; the same dict run_transformer_forward takes):
      src_embedding, tgt_embedding, output_projection, encoder_layers, decoder_layers
    config keys:
      pad_id, start_id, vocab_size, smoothing, num_heads
    """
    # TODO: shift targets right, run the forward pass, build smoothed targets, and average the KL loss over non-pad tokens.
    pad_id = config['pad_id']
    start_id = config['start_id']
    num_heads = config['num_heads']
    vocab_size = config['vocab_size']
    smoothing = config['smoothing']
    gold_tokens = tgt_batch.clone()
    
    
    shifted_tgts = shift_targets_right_with_start_token(tgt_batch,start_id)
    log_probs = run_transformer_forward(src_batch,shifted_tgts,model_params,num_heads,pad_id)
    
    smooth_dist = build_uniform_smoothing_distribution(log_probs.shape,vocab_size,0.1)
    
    smooth_dist = set_confidence_on_gold_tokens(smooth_dist,gold_tokens,smoothing)
    smooth_dist = zero_pad_column_and_pad_token_rows(smooth_dist,gold_tokens,pad_id)

    kl_loss = compute_label_smoothed_kl_loss(log_probs,smooth_dist)
    loss = average_loss_over_non_pad_tokens(kl_loss,tgt_batch,pad_id)
    
    
    
    return loss

# Step 72 - run_training_step_with_backprop
import torch

def run_training_step_with_backprop(src_batch, tgt_batch, parameter_list, model_params, optimizer_state, step_number, config):
    """Run one training iteration: zero grads, forward, backward, Noam LR, Adam step.

    Returns the scalar loss value for the step as a Python float.
    """
    # TODO: zero grads, compute loss, backward, look up Noam LR, apply Adam step
    d_model = config['d_model']
    warmup_steps = config['warmup_steps']
    zero_all_parameter_gradients(parameter_list)

    loss = compute_batch_training_loss(src_batch,tgt_batch,model_params,config)
    loss.backward()

    lr = compute_noam_learning_rate(step_number,d_model,warmup_steps)
    optimizer_state = apply_adam_step_to_all_parameters(parameter_list,optimizer_state,lr)
    for i,p in enumerate(parameter_list):
        if p.requires_grad and p.grad is None:
            print(i)
            print(len(parameter_list))
    #print(all(p.grad is not None for p in params if p.requires_grad))

    return loss.item()

# Step 73 - run_training_loop_for_steps
def run_training_loop_for_steps(batches, parameter_list, model_params, optimizer_state, num_steps, config):
    """Run num_steps training iterations, cycling through batches, and return per-step losses."""
    # TODO: iterate for num_steps steps, calling run_training_step_with_backprop each time
    losses = []
    for i in range(1,num_steps+1):
        loss = run_training_step_with_backprop(batches[(i-1) % len(batches)][0],batches[(i-1) % len(batches)][1],parameter_list,model_params,optimizer_state,i,config)
        losses.append(loss)

    return losses

# Step 74 - pick_next_token_by_argmax
import torch

def pick_next_token_by_argmax(final_step_logits):
    """Greedy: return argmax token id per batch row.

    final_step_logits: FloatTensor of shape (batch, vocab_size)
    returns: LongTensor of shape (batch,)
    """
    # TODO: pick the next greedy token id by taking the argmax over the vocab axis
    return torch.argmax(final_step_logits,dim=-1)

# Step 75 - compute_length_penalty
def compute_length_penalty(sequence_length, alpha):
    # TODO: return the Google NMT length penalty for the given sequence_length and alpha.
    return ((5+sequence_length)/6)**alpha

# Step 76 - compute_candidate_scores
import torch

def compute_candidate_scores(beam_scores, next_token_log_probs):
    # TODO: add each beam's running log-prob to its row of next-token log probs.
    return   next_token_log_probs+ beam_scores.unsqueeze(-1)

# Step 77 - select_top_k_candidates
import torch

def select_top_k_candidates(candidate_scores, k):
    # TODO: pick the top k (beam_index, token_id, score) triples from candidate_scores
    shape = candidate_scores.shape
    candidate_scores = candidate_scores.flatten()
    topk =  torch.topk(candidate_scores,k,dim=-1)
    top_k_beams = {} 
    top_k_beams['scores'] = topk[0]
    beams = []
    token_ids = []
    for k in topk[-1]:
        beams.append(k // shape[-1])
        token_ids.append(k % shape[-1])

    top_k_beams['token_ids'] = torch.Tensor(token_ids).to(torch.int64)
    top_k_beams['beam_indices'] = torch.Tensor(beams).to(torch.int64)
    return top_k_beams

# Step 78 - append_tokens_to_beam_sequences
import torch

def append_tokens_to_beam_sequences(beam_sequences, beam_indices, token_ids):
    # TODO: gather parent beam rows and append the new token ids as the last column
    return torch.hstack((beam_sequences[beam_indices],token_ids.unsqueeze(-1)))

# Step 79 - mark_finished_beams
import torch

def mark_finished_beams(token_ids, finished_flags, end_token_id):
    # TODO: return updated boolean finished flags for each beam given the new token ids
    return torch.where((token_ids == end_token_id) | (finished_flags == True),True,False)

# Step 80 - select_best_finished_beam
def select_best_finished_beam(finished_sequences, finished_scores, alpha):
    # TODO: return the finished beam with the highest length-penalized score
    res = {}
    res['sequence'] = None
    res['score'] = - torch.inf
    for i,s in enumerate(finished_sequences):
        score = finished_scores[i]/ compute_length_penalty(len(s),alpha)
        if score > res['score']:
            res['sequence'] = s
            res['score'] = score

    return res

