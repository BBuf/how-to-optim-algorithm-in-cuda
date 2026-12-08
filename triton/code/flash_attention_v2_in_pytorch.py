import torch

def standard_softmax_attention(Q, K, V):
    """
    执行标准的PyTorch softmax和attention计算。
    """
    dtype = torch.float32 if Q.dtype in (torch.float16, torch.bfloat16) else Q.dtype
    weights = torch.softmax(Q.to(dtype) @ K.to(dtype).T, dim=1)
    return weights.to(Q.dtype), (weights @ V.to(dtype)).to(Q.dtype)

def flash_attention_v2(Q, K, V, B_r=64, B_c=768):
    """
    使用分块计算和在线softmax校正执行flash attention v2算法。
    """
    if Q.ndim != 2 or K.ndim != 2 or V.ndim != 2:
        raise ValueError("Q, K and V must be matrices")
    rows, depth = Q.shape
    keys, key_depth = K.shape
    if keys == 0 or keys != V.shape[0] or depth != key_depth:
        raise ValueError("incompatible Q, K and V shapes or empty key set")
    if B_r <= 0 or B_c <= 0:
        raise ValueError("tile sizes must be positive")
    if not (Q.dtype == K.dtype == V.dtype and Q.device == K.device == V.device):
        raise ValueError("Q, K and V must share a dtype and device")
    acc_dtype = torch.float32 if Q.dtype in (torch.float16, torch.bfloat16) else Q.dtype
    O = Q.new_zeros((rows, V.shape[1]), dtype=acc_dtype)
    l = Q.new_zeros((rows, 1), dtype=acc_dtype)
    m = Q.new_full((rows, 1), -torch.inf, dtype=acc_dtype)

    # 对应伪代码的第3行，for 1<=i<T_r，注意这里是把Q分成了Tr=[N/B_r]块，每一块的大小是[B_r, d]这么大
    # 所以在python实现的时候就直接通过一个步长为B_r的循环来处理
    for i in range(0, rows, B_r):
        Qi = Q[i:i+B_r, :].to(acc_dtype)
        # 对应伪代码的第 6 行，for 1<=j<=T_c，注意这里是把K, V分成了T_c=[N/B_c]块，每一块的大小是[B_c, d]这么大
        # 所以在python实现的时候就直接通过一个步长为B_c的循环来处理 
        for j in range(0, keys, B_c):  # 遍历 K、V 块
            Kj = K[j:j+B_c, :].to(acc_dtype)
            Vj = V[j:j+B_c, :].to(acc_dtype)

            # 对应伪代码的第8行：on chip, compute Sij，Sij的形状是[B_r, B_c]
            Sij = Qi @ Kj.T
            # 对应伪代码的第9行求m_i^(j)的操作，mi_new的形状是B_r
            mi_new = torch.max(torch.column_stack([m[i:i+B_r], torch.max(Sij, dim=1).values[:, None]]), dim=1).values[:, None]
            # 对应伪代码的第9行求Pij_hat的操作，Pij_hat的形状是(B_r x B_c)，和Sij一致
            Pij_hat = torch.exp(Sij - mi_new)
            # 对应伪代码的第9行求lij的操作
            l[i:i+B_r] = torch.exp(m[i:i+B_r] - mi_new) * l[i:i+B_r] + torch.sum(Pij_hat, dim=1)[:, None]
            # 对应伪代码的第10行求O_ij的操作
            O[i:i+B_r] = O[i:i+B_r] * torch.exp(m[i:i+B_r] - mi_new) + Pij_hat @ Vj
            m[i:i+B_r] = mi_new

    O = O / l  # 对应伪代码第12行，根据softmax的分母校正输出
    return O.to(Q.dtype)


if __name__ == "__main__":
    torch.manual_seed(0)
    Q = torch.randn(19, 8)
    K = torch.randn(31, 8)
    V = torch.randn(31, 5)
    _, expected = standard_softmax_attention(Q, K, V)
    actual = flash_attention_v2(Q, K, V, B_r=7, B_c=11)
    torch.testing.assert_close(actual, expected)
