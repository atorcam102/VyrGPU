# Security policy

VyrGPU loads into other processes (app-local DLLs) and talks to GPU drivers,
so security issues matter.

## Supported versions

Only the `main` branch is supported. VyrGPU is experimental and not intended
for production systems.

## Reporting a vulnerability

Please **do not** open a public issue. Use GitHub's
[private vulnerability reporting](https://github.com/atorcam102/VyrGPU/security/advisories/new).
Include:
* steps to reproduce;
* the affected component (`layer/`, `src/core/`, `tools/`);
* the impact.

You should get an answer within 14 days.

## Scope and design guarantees

* VyrGPU never installs drivers, never modifies system files and never
  disables Windows security features.
* The layer is only active for an application whose folder contains its DLLs.
  Removing the three DLLs undoes it completely.
* Reports about bypassing anti-cheat or DRM are out of scope: such use is
  explicitly unsupported.
