<div align="center">

<img src="https://raw.githubusercontent.com/julianholland/ALomancy/master/docs/_static/alomancy_logo.png" alt="ALomancy logo" width="200"/>

# ALomancy

**Modular active learning for machine-learned interatomic potentials**

### [Read the documentation at alomancy.readthedocs.io](https://alomancy.readthedocs.io/en/latest/)

[![PyPI version](https://badge.fury.io/py/alomancy.svg)](https://badge.fury.io/py/alomancy)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://github.com/julianholland/ALomancy/workflows/CI%2FCD%20Pipeline/badge.svg)](https://github.com/julianholland/ALomancy/actions)
[![codecov](https://codecov.io/gh/julianholland/ALomancy/branch/master/graph/badge.svg)](https://codecov.io/gh/julianholland/ALomancy)
[![Documentation Status](https://readthedocs.org/projects/alomancy/badge/?version=latest)](https://alomancy.readthedocs.io/en/latest/)

</div>

---

ALomancy runs the whole active-learning loop for a machine-learned interatomic
potential (MLIP): train a model, explore new structures with it, pick the ones worth
labelling, label them with DFT on your HPC system, and repeat. You describe the run
in one YAML config. Every stage is a module chosen by name, so changing the MLIP, the
exploration method, the DFT code or the selection strategy is a one-line edit.

**All documentation, from the first run to every config setting, is at
[alomancy.readthedocs.io](https://alomancy.readthedocs.io/en/latest/).**

## Get started

Install ALomancy with one MLIP backend (MACE or SevenNet, in separate environments):

```bash
pip install 'alomancy[mace]'
```

Register your HPC system once per machine. The wizard records its scheduler,
partitions and environment, and installs ALomancy there:

```bash
alomancy add-hpc
```

Then write a config and run it:

```bash
alomancy run config.yaml
```

[Run your first active-learning loop](https://alomancy.readthedocs.io/en/latest/tutorials/first_run.html)
walks through a complete config, and tested configs for every workflow and backend
are in [`examples/configs/`](https://github.com/julianholland/ALomancy/tree/master/examples/configs).

## Documentation

| | |
|---|---|
| **Tutorials** | [Run your first active-learning loop](https://alomancy.readthedocs.io/en/latest/tutorials/first_run.html), [explore structures with EZGA](https://alomancy.readthedocs.io/en/latest/tutorials/explore_with_ezga.html) |
| **How-to guides** | [Install](https://alomancy.readthedocs.io/en/latest/how-to/install.html), [set up an HPC system](https://alomancy.readthedocs.io/en/latest/how-to/set_up_an_hpc.html), [swap any stage](https://alomancy.readthedocs.io/en/latest/how-to/swap_modules.html), [start from existing data](https://alomancy.readthedocs.io/en/latest/how-to/start_from_existing_data.html) |
| **Reference** | [Configuration](https://alomancy.readthedocs.io/en/latest/reference/configuration/index.html), [command line](https://alomancy.readthedocs.io/en/latest/reference/cli.html), [loop reports](https://alomancy.readthedocs.io/en/latest/reference/reports.html), [changelog](https://alomancy.readthedocs.io/en/latest/reference/changelog.html) |
| **Explanation** | [How ALomancy works](https://alomancy.readthedocs.io/en/latest/explanation/how_alomancy_works.html) |
| **Contributing** | [Development setup and checks](https://alomancy.readthedocs.io/en/latest/contributing/index.html) |

## Citation

If you use ALomancy in your research, please cite:

```bibtex
@software{alomancy,
  title   = {ALomancy: Modular Active Learning Workflows for Modern Computational Chemistry},
  author  = {Julian Holland},
  year    = {2025},
  url     = {https://github.com/julianholland/ALomancy},
  version = {1.0.0}
}
```

## License

MIT.

## Acknowledgments

The Fritz Haber Institute of the Max Planck Society.

## Support

- Documentation: [alomancy.readthedocs.io](https://alomancy.readthedocs.io)
- Bug reports and questions: [GitHub Issues](https://github.com/julianholland/ALomancy/issues)
- Email: holland@fhi.mpg.de
