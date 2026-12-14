# MLOps-Final-project

## Status badges:
[![CICD](https://github.com/DSE-8/MLOps-Final-project/actions/workflows/CICD.yml/badge.svg)](https://github.com/DSE-8/MLOps-Final-project/actions/workflows/CICD.yml)

## Team
- Muhammad Tahir
- Iñaki Garin
- Diego Suarez

## Deploy links:
- API: https://mlops-final-project-latest-puxo.onrender.com
- GUI: https://mlops-final-project-bbel.onrender.com

## Delivery dates

- 11/1 : **Submission deadline. Report + Presentation**
    - Status: Pending
- 11/1 : **Presentation. (max 12 min)**
    - Status: Pending

## How to use

<details>
<summary><strong>Make</strong></summary>

<details>

Commands to automate some functions.

<summary><strong>Essential and used in CICD</strong></summary>

Essential commands used in CICD and used to develop the code.

Runs the API with auto reload.
```bash
make run-api
```

Runs gradio locally (run `make run-api` first).
```bash
make run-gui
```

Build the docker image.
```bash
make docker-build
```

Run the docker image at port 8000.
```bash
make docker-run
```

Run linters and formatting.
```bash
make refactor
```

Check everything passes all necessary checks and tests.
```bash
make all
```
</details>

<details>
<summary><strong>Convenience</strong></summary>

Useful commands to clean the enviroment and data and other auxiliary functions.

Checks used space in the repository.
```bash
make space
```

Removes the enviroment and cleans the pycache.
```bash
make clean
```

Removes only enviroment.
```bash
make clean_enviroment
```

Removes only the directories "\_\_pycache\_\_".
```bash
make clean_cache
```

Runs jupyter lab in the terminal.
```bash
make run-jupyter
```
</details>
</details>
