Generate a concise Git commit message based on the staged diff.

## Format

`<type>(<scope>): <subject>`

- **<type>**: Must be one of: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`.
- **<scope>**: A short noun identifying the affected module, file, or component (e.g., `auth`, `api`, `cli`, `config`). Omit parentheses if the change is global.
- **<subject>**:
  - Use the imperative, present tense (e.g., "add", "fix", "remove" — not "added", "fixes", "removed").
  - Start with a lowercase letter.
  - Keep the entire first line (including type and scope) strictly under 50 characters.
  - Do not end with a period.

## Body (Optional)

- Leave one blank line after the subject.
- Only include a body if the change requires non-obvious context or spans multiple unrelated files.
- Keep it to 1–3 concise bullet points explaining _why_ the change was made, wrapped at 72 characters.
- Do not wrap the response in markdown code blocks. Output only the raw commit message.

## Examples

feat(auth): add token refresh endpoint
fix(parser): handle empty string input
docs(readme): update installation steps
style(lint): apply ruff formatting rules
refactor(db): simplify connection pooling
test(api): add unit tests for user lookup
chore(deps): bump dependencies to latest
