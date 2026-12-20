# 3. A tool's identity is its code fingerprint plus settings

Stored Results are reused only while the Tool that made them is unchanged, so laceleaf has to decide what counts as the same Tool. A Tool's identity is a fingerprint of its function, the helpers and constants it reaches in the same file, and its Settings; `@laceleaf.tool(version=...)` replaces the code part of that fingerprint when the author wants to decide for themselves. Editing code reruns affected Units by default, which favours correct stored Results over the cost of reruns.
