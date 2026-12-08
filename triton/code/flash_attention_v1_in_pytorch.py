import torch

def standard_softmax_attention(Q, K, V):
    """
    执行标准的pytorch softmax和attention计算。
    """
    dtype = torch.float32 if Q.dtype in (torch.float16, torch.bfloat16) else Q.dtype
    weights = torch.softmax(Q.to(dtype) @ K.to(dtype).T, dim=1)
    return weights.to(Q.dtype), (weights @ V.to(dtype)).to(Q.dtype)

def flash_attention(Q, K, V, B_r=64, B_c=768):
    """
    使用分块计算和在线softmax校正执行flash attention算法。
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

    # 对应伪代码的第5行，for 1<=j<=T_c，注意这里是把K, V分成了T_c=[N/B_c]块，每一块的大小是[B_c, d]这么大
    # 所以在python实现的时候就直接通过一个步长为B_c的循环来处理
    for j in range(0, keys, B_c):
        # 下面三行就对应了伪代码的第6行，Load Kj, Vj from HBM to on-chip SRAM
        # 但是这里是单纯的 python 实现，我们不可能真的把这一块内存从HBM上放到SRAM上
        # 这里只是一个伪代码的逻辑说明，可以假装它做到了，因为在Triton里面真的可以在Python层做到。
        j_end = j + B_c
        Kj = K[j:j_end, :].to(acc_dtype)
        Vj = V[j:j_end, :].to(acc_dtype)

        # 对应伪代码的第7行，for 1<=i<T_r，注意这里是把Q分成了Tr=[N/B_r]块，每一块的大小是[B_r, d]这么大
        # 所以在python实现的时候就直接通过一个步长为B_r的循环来处理
        for i in range(0, rows, B_r):
            i_end = i + B_r
            mi = m[i:i_end, :]
            li = l[i:i_end, :]
            Oi = O[i:i_end, :]
            Qi = Q[i:i_end, :].to(acc_dtype)

            # 对应伪代码的第9行：on chip, compute Sij，Sij的形状是[B_r, B_c]
            Sij = Qi @ Kj.T
            # 对应伪代码的第10行
            mij_hat = torch.max(Sij, dim=1).values[:, None]
            pij_hat = torch.exp(Sij - mij_hat)
            lij_hat = torch.sum(pij_hat, dim=1)[:, None]

            # 对应伪代码的第11行求mi_new的操作，注意这里要对两个张量求整体的max，所以才有这个stack操作
            mi_new = torch.max(torch.column_stack([mi, mij_hat]), dim=1).values[:, None]
            # 对应伪代码的第11行求li_new的操作
            li_new = torch.exp(mi - mi_new) * li + torch.exp(mij_hat - mi_new) * lij_hat
            # 对应伪代码的第12行，更新O_i。这里容易有一个疑问，伪代码上有一个diag操作，为什么下面的实现忽略了
            # 这是因为这个diag是作用在vector上的，实际上是为了在伪代码上能对应上维度，而PyTorch的实现是自动
            # 支持张量广播机制的，所以这里可以直接计算。
            O_i = (li * torch.exp(mi - mi_new) * Oi / li_new) + (torch.exp(mij_hat - mi_new) * pij_hat / li_new) @ Vj

            # 对应伪代码的第13行，更新m_i，l_i，O_i。
            m[i:i_end, :] = mi_new
            l[i:i_end, :] = li_new
            O[i:i_end, :] = O_i

    return O.to(Q.dtype)


if __name__ == "__main__":
    torch.manual_seed(0)
    Q = torch.randn(19, 8)
    K = torch.randn(31, 8)
    V = torch.randn(31, 5)
    _, expected = standard_softmax_attention(Q, K, V)
    actual = flash_attention(Q, K, V, B_r=7, B_c=11)
    torch.testing.assert_close(actual, expected)
