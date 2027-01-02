# Modern processor unit dependency recipe

`jittor-ms-swift-modern-unit-recipe==0.1.0` is a separate dependency recipe distribution with module `jittor_ms_swift_modern_unit_recipe`. It exposes version metadata and a framework-free `check_versions()` only. It provides no SDK, runtime hook or private adapter and grants no official-file, numerical or device acceptance.

Use it with the explicit repository selection `--profile modern-processor-only`, limited to the four declared complete official processor files. Its real Requires-Dist declares the modern nine-package recipe and Hub1.5.0, retains TRL0.26.2 and fixes Swift to the ff512877 source. The root project and its Transformers4.57.6/PEFT0.17.1 recipe remain separate.

The task coordinator must normally install it into a new prefix whose parent has neither Jittor nor the old `jittor-ms-swift` distribution. Install Core/compat C1 from the verified real VCS checkout first, then normally install this project's built wheel and required vision dependencies and run complete pip check. Do not inherit the old integration, ignore dependencies or rewrite METADATA. `jittor==2.0.2` alone does not prove C1: execution still checks the local source lock, actual VCS/RECORD and26 source files. Source, host and package checks do not replace subsequent execution of the complete original files.
