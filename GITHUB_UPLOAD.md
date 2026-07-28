# Publish to GitHub

Target repository:

```text
https://github.com/cooker-ai/RoadDM
```

## GitHub CLI

Authenticate on your own machine:

```bash
gh auth login
```

Then, from the repository root:

```bash
bash scripts/publish_to_github.sh public
```

The script initializes Git when needed, commits the files, creates the repository
if it does not exist, or pushes to the existing repository.

Do not paste access tokens into chat messages or commit them to the repository.
