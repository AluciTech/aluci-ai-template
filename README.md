# Aluci's AI Project Template

## Overview

This repository provides a reusable template for creating python projects that follow Aluci's engineering and documentation standards. It is intended for internal teams and developers who want to quickly set up a new project with a consistent structure and best practices.

## Quick Start

### AI Agents

**Copy the template prompt** and paste it into your coding agent, from your project's folder:

```text
Set up this project with Aluci's AI Project Template from
https://codeberg.org/Aluci/aluci-ai-template. Clone it into a temporary directory,
then copy pyproject.toml, .python-version, .gitignore, .pre-commit-config.yaml,
src/, docs/templates/, LICENSE, AI_USAGE.md, and .github/ISSUE_TEMPLATE/ here.
Run "git init" if this is not a git repository yet, since the code relies on it.
Treat src/models/ and notebooks/ as examples: keep only what this project needs,
and update src/main.py and the settings template to match. Set the project name
and description in pyproject.toml, then run "uv sync", or
"uv sync --extra amd --no-group torch" for AMD GPUs. Write README.md from the
template's "README Template" section, replacing every placeholder with details
checked against this code. Keep the early development warning unless I say the
project is production ready. In AI_USAGE.md, list the AI tools used, including
yourself, and check only the areas that apply. Leave every "Human Oversight &
Ethics" box for me. Ask before changing existing files or a different license,
then tell me what I still need to verify.
```

### Manual

**Clone this repository** using:

```bash
git clone https://codeberg.org/Aluci/aluci-ai-template.git
```

Then install the dependencies from inside the cloned folder.

#### Default Setup (Nvidia GPU and ARM)

```bash
uv sync
```

#### AMD Setup

```bash
uv sync --extra amd --no-group torch
```

## README Template

You can use the following as a starting point for your project's README file. Make sure to fill in the placeholders with relevant information about your project.

````markdown
# Name of the project

In case of early development, please include a warning:

> [!WARNING]
> This project is in early development and is not yet ready for production use.

## Overview

This project is a [brief description of the project]. It aims to [describe the main goal or functionality of the project].

## Setup

### Requirements

If there are any requirements, please list them here.


### Default Setup (Nvidia GPU and ARM)

```bash
uv sync
```

### AMD Setup

```bash
uv sync --extra amd --no-group torch
```

## Usage

Always include a usage section, even if it's just a single command.

## License

This project is licensed under the Apache License (Version 2.0).

See the [LICENSE](LICENSE) file for details.

## AI Usage Transparency

This project occasionally uses AI tools such as ChatGPT to assist with development.
For more details, see [AI_USAGE.md](./AI_USAGE.md).
````

## License

This project is licensed under the Apache License (Version 2.0).

See the [LICENSE](LICENSE) file for details.

## AI Usage Transparency

This project occasionally uses AI tools such as ChatGPT to assist with development.
For more details, see [AI_USAGE.md](./AI_USAGE.md).
