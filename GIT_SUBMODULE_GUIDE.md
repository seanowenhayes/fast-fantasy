# Git Submodule Setup Guide

## What Was Done

Successfully converted the nested `Fantasy-Premier-League` repository to a proper git submodule.

### Changes Made

1. **Initialized Git Repository**: Created main git repo for `fast-fantasy`
2. **Converted to Submodule**: Added `data/Fantasy-Premier-League` as a git submodule
3. **Created .gitignore**: Added standard Python/Jupyter .gitignore

## How to Use Submodules

### Cloning This Repository

When someone clones your repository, they need to initialize submodules:

```bash
# Clone your repository
git clone <your-repo-url>

# Initialize and update submodules
git submodule init
git submodule update
```

Or in one command:
```bash
git clone --recurse-submodules <your-repo-url>
```

### Updating the Fantasy-Premier-League Data

To get the latest FPL data:

```bash
cd data/Fantasy-Premier-League
git pull origin master
cd ../..
git add data/Fantasy-Premier-League
git commit -m "Update FPL data to latest"
```

### Checking Submodule Status

```bash
git submodule status
```

## Benefits

✅ Properly tracks the external repository  
✅ Can easily update to latest FPL data  
✅ Avoids committing large data files to your main repo  
✅ Clear separation between your code and external data  

## Files Created

- `.gitmodules` - Submodule configuration
- `.gitignore` - Ignores Python cache, notebooks checkpoints, CSV files
