import torch

def standard_softmax_attention(Q, K, V):
    """
    执行标准的pytorch softmax和attention计算。
    """
    dtype = torch.float32 if Q.dtype in (torch.float16, torch.bfloat16) else Q.dtype
    weights = torch.softmax(Q.to(dtype) @ K.to(dtype).T, dim=1)
    return weights.to(Q.dtype), (weights @ V.to(dtype)).to(Q.dtype)

def safe_softmax_attention(Q, K, V):
    """
    执行安全的softmax和attention计算。
    """
    dtype = torch.float32 if Q.dtype in (torch.float16, torch.bfloat16) else Q.dtype
    S_mat = Q.to(dtype) @ K.to(dtype).T
    row_max = torch.max(S_mat, dim=1).values[:, None]
    input_safe = S_mat - row_max
    softmax_numerator = torch.exp(input_safe)
    softmax_denominator = torch.sum(softmax_numerator, dim=1)[:, None]
    safe_softmax = softmax_numerator / softmax_denominator
    matmul_result = safe_softmax @ V.to(dtype)
    return safe_softmax.to(Q.dtype), matmul_result.to(Q.dtype)

if __name__ == "__main__":
    torch.manual_seed(0)
    Q = torch.randn(19, 8)
    K = torch.randn(31, 8)
    V = torch.randn(31, 5)
    expected_weights, expected_output = standard_softmax_attention(Q, K, V)
    weights, output = safe_softmax_attention(Q, K, V)
    torch.testing.assert_close(weights, expected_weights)
    torch.testing.assert_close(output, expected_output)
