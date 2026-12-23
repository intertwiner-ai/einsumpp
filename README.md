# einsum++

einsum++ is a just-in-time compiler for einsum expressions in PyTorch. It works like `torch.einsum`, but a single expression can
also contain

* convolutions,
* sparse gather operations, as used in message passing graph neural networks, and
* Clebsch–Gordan products over SO(3), as used in equivariant neural networks.

For each new expression and each new combination of tensor sizes, einsum++ generates many C++ or CUDA implementations, compiles and
times them on your machine, and keeps the fastest. It supports automatic differentiation through PyTorch's autograd.

This repository contains the **trial version** as ready-built packages, and is the place to report problems. It does not contain the
source code.

## Installation

einsum++ needs PyTorch and a C++ compiler. Install PyTorch first, then the einsum++ package for your PyTorch version, for example for
PyTorch 2.11:

```bash
pip install einsumpp -f https://intertwiner.ai/einsumpp/torch-2.11.html
```

To find out which version of PyTorch you have, run `python -c "import torch; print(torch.__version__)"`. The first two numbers count.

| | Supported |
|---|---|
| **PyTorch** | 2.7 to 2.16 |
| **Python** | 3.9 to 3.15, as far as your PyTorch version supports it |
| **macOS** | Apple silicon, CPU only. macOS 11 or later, or macOS 14 or later with PyTorch 2.12 and above |
| **Linux** | x86_64, CPU and NVIDIA GPUs |

* **macOS:** the compiler comes with Apple's command line tools (`xcode-select --install`).
* **Linux:** install `g++` or `clang++`, and preferably OpenBLAS (`libopenblas0` on Debian and Ubuntu).
* **NVIDIA GPUs:** you also need the CUDA toolkit with the `nvcc` compiler, which PyTorch does not include.

## Example

```python
import torch
import einsumpp

# a matrix product
A = torch.randn(100, 100)
B = torch.randn(100, 50)
R = einsumpp.einsum('ij,jk->ik', A, B)

# a convolution of a signal of length 10 with a kernel of length 3
F = torch.randn(10)
W = torch.randn(3)
R = einsumpp.einsum('i,j->k;conv(i,j,k)', F, W)

# a Clebsch-Gordan product of SO(3) representations of order 2 and 1, projected to order 1
x = torch.randn(4, 5)
y = torch.randn(3)
R = einsumpp.einsum('ai,j->am;cg(i,j,m=1)', x, y)
```

The first call with a new expression or new tensor sizes takes from a second to a minute or more, because einsum++ searches for the
fastest implementation. Later calls in the same Python process use that implementation straight away. einsum++ therefore pays off when
the same expressions are used many times, for example in a training loop.

## The trial version

* It works for 30 days from the first use, but not beyond the expiry date of the package, which is shown when einsum++ is imported.
* Every dimension of every tensor can have a length of at most 128.
* You may use it for non-commercial personal projects, for academic research and teaching, and to evaluate it in a company. Use in
  production is not included.

The [license](LICENSE.txt) has the exact terms. For anything else, please contact us at [info@intertwiner.ai](mailto:info@intertwiner.ai).

einsum++ runs entirely on your computer and does not send any data.

## Documentation and help

* The documentation is at [intertwiner.ai/einsumpp/docs](https://intertwiner.ai/einsumpp/docs/).
* Please report problems and suggestions under [Issues](https://github.com/intertwiner-ai/einsumpp/issues). It helps to include the
  einsum expression, the sizes of the tensors, the complete error message, and the output of
  `python -c "import einsumpp; einsumpp.show_config()"`. Issues are public, so please leave out anything confidential.

## Paper

The algorithms behind einsum++ are described in the paper
[einsum++: An Optimizing Generalized Einsum Compiler](https://arxiv.org/abs/2612.36277) (arXiv:2612.36277). If you use einsum++ in your
research, please cite it:

```bibtex
@misc{kondor2026einsumpp,
  title         = {einsum++: An Optimizing Generalized Einsum Compiler},
  author        = {Risi Kondor},
  year          = {2026},
  eprint        = {2612.36277},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.36277}
}
```

## License

Copyright (c) 2026 Intertwiner Inc. All rights reserved. einsum++ is proprietary software, see [LICENSE.txt](LICENSE.txt). It contains
third-party components, which are listed with their licenses in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
