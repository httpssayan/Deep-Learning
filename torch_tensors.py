
import torch

print("PYTORCH TENSOR PRACTICE")
print("=" * 40)

# 1. Scalar tensor
a = torch.tensor(5)
print("1. Scalar:", a)

# 2. Vector
b = torch.tensor([1, 2, 3])
print("2. Vector:", b)

# 3. Matrix
c = torch.tensor([[1, 2], [3, 4]])
print("3. Matrix:\n", c)

# 4. Zeros
d = torch.zeros(2, 3)
print("4. Zeros:\n", d)

# 5. Ones
e = torch.ones(2, 3)
print("5. Ones:\n", e)

# 6. Random uniform
f = torch.rand(2, 3)
print("6. Random uniform:\n", f)

# 7. Random normal
g = torch.randn(2, 3)
print("7. Random normal:\n", g)

# 8. Range
h = torch.arange(10)
print("8. Range:", h)

# 9. Full tensor
i = torch.full((2, 2), 7)
print("9. Full:\n", i)

# 10. Shape
print("10. Shape:", c.shape)

# 11. Dimensions
print("11. Dimensions:", c.ndim)

# 12. Data type
print("12. Data type:", c.dtype)

# 13. Convert dtype
j = c.float()
print("13. Float tensor:", j)

# 14. Indexing
print("14. Element:", c[0, 1])

# 15. Row slicing
print("15. First row:", c[0, :])

# 16. Column slicing
print("16. First column:", c[:, 0])

# 17. Reshape
k = torch.arange(12).reshape(3, 4)
print("17. Reshape:\n", k)

# 18. Flatten
print("18. Flatten:", k.flatten())

# 19. Unsqueeze
print("19. Unsqueeze:", b.unsqueeze(0).shape)

# 20. Squeeze
print("20. Squeeze:", b.unsqueeze(0).squeeze().shape)

# 21. Addition
print("21. Addition:", torch.tensor([1, 2]) + torch.tensor([3, 4]))

# 22. Multiplication
print("22. Multiplication:", torch.tensor([2, 3]) * torch.tensor([4, 5]))

# 23. Mean
print("23. Mean:", torch.mean(torch.tensor([1., 2., 3.])))

# 24. Sum
print("24. Sum:", torch.sum(torch.tensor([1, 2, 3])))

# 25. Matrix multiplication
A = torch.tensor([[1., 2.], [3., 4.]])
B = torch.tensor([[5., 6.], [7., 8.]])
print("25. Matrix multiplication:\n", A @ B)

# 26. Broadcasting
A = torch.tensor([[1, 2, 3], [4, 5, 6]])
b = torch.tensor([10, 20, 30])
print("26. Broadcasting:\n", A + b)

# 27. Square root
print("27. Square root:", torch.sqrt(torch.tensor([4., 9., 16.])))

# 28. Exponential
print("28. Exponential:", torch.exp(torch.tensor([1., 2.])))

# 29. Device transfer
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

x = torch.randn(3, 3).to(device)
print("29. Device:", x.device)

# 30. GPU matrix multiplication
A = torch.randn(100, 100).to(device)
B = torch.randn(100, 100).to(device)

C = A @ B
print("30. GPU matrix multiplication:", C.shape)

print("\nALL 30 OPERATIONS COMPLETED!")
