
import torch

print("=" * 45)
print("PYTORCH AUTOGRAD PRACTICE")
print("=" * 45)

# --------------------------------
# 1. CREATE TENSOR
# --------------------------------

x = torch.tensor(3.0, requires_grad=True)

print("\n1. Input tensor:", x)
print("Requires grad:", x.requires_grad)


# --------------------------------
# 2. SIMPLE DIFFERENTIATION
# y = x^2
# --------------------------------

y = x**2

y.backward()

print("\n2. Function: y = x^2")
print("Output:", y.item())
print("Gradient:", x.grad.item())


# --------------------------------
# 3. COMPLEX FUNCTION
# f(x) = 3x^2 + 2x + 5
# --------------------------------

x = torch.tensor(2.0, requires_grad=True)

f = 3*x**2 + 2*x + 5

f.backward()

print("\n3. Complex function")
print("Output:", f.item())
print("Gradient:", x.grad.item())


# --------------------------------
# 4. MULTIPLE VARIABLES
# z = x^2 + 3y^2
# --------------------------------

x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)

z = x**2 + 3*y**2

z.backward()

print("\n4. Multiple variables")
print("Gradient x:", x.grad.item())
print("Gradient y:", y.grad.item())


# --------------------------------
# 5. GRADIENT ACCUMULATION
# --------------------------------

x = torch.tensor(2.0, requires_grad=True)

(x**2).backward()

print("\n5. First gradient:", x.grad.item())

(x**2).backward()

print("Accumulated gradient:", x.grad.item())


# --------------------------------
# 6. ZERO GRADIENT
# --------------------------------

x.grad.zero_()

print("\n6. Cleared gradient:", x.grad.item())


# --------------------------------
# 7. NO GRAD
# --------------------------------

x = torch.tensor(3.0, requires_grad=True)

with torch.no_grad():
    y = x**2

print("\n7. No-grad mode:", y.requires_grad)


# --------------------------------
# 8. DETACH
# --------------------------------

x = torch.tensor(3.0, requires_grad=True)

y = x**2
z = y.detach()

print("\n8. Detached tensor:", z)
print("Requires grad:", z.requires_grad)
print("Grad function:", z.grad_fn)


# --------------------------------
# 9. MANUAL VS AUTOGRAD
# --------------------------------

x = torch.tensor(2.0, requires_grad=True)

f = x**3 + 2*x**2 + 5*x

f.backward()

autograd_result = x.grad.item()

manual_result = 3*2**2 + 4*2 + 5

print("\n9. Manual vs Autograd")
print("Autograd:", autograd_result)
print("Manual:", manual_result)


# --------------------------------
# 10. GPU VERIFICATION
# --------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

x = torch.tensor(
    3.0,
    device=device,
    requires_grad=True
)

y = x**2 + 2*x

y.backward()

print("\n10. GPU verification")
print("Selected device:", device)
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Output:", y.item())
print("Gradient:", x.grad.item())


# --------------------------------
# 11. GPU MATRIX COMPUTATION
# --------------------------------

A = torch.randn(1000, 1000, device=device)
B = torch.randn(1000, 1000, device=device)

C = A @ B

if device.type == "cuda":
    torch.cuda.synchronize()

print("\n11. Matrix multiplication")
print("Output shape:", C.shape)
print("Device:", C.device)

print("\nALL AUTOGRAD EXERCISES COMPLETED!")
