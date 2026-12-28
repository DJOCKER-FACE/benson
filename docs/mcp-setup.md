# Use Benson from a coding agent on Mac

Benson runs as a local MCP server over standard input and output (stdio). The client starts the Benson executable on the Mac whose desktop you want to control. No HTTP URL or separate server is needed.

Install `Benson.app` in `/Applications`, open it once, and follow its setup. Allow Accessibility for desktop controls and Screen Recording if you intend to use screenshots. Before testing MCP, close browser tabs with banking, payment, or password-manager pages: Benson's MCP server does not yet hide those tabs. See [how Benson handles privacy](how-it-works.md).

## T3 Code

1. Open **Settings → MCP** for the local Mac environment and choose **Add server** in the section for servers your agents use.
2. Add a local command with these values:

   | Field | Value |
   | --- | --- |
   | Name | `benson` |
   | Command | `/Applications/Benson.app/Contents/MacOS/Benson` |
   | Arguments | `--mcp` (one argument) |

   Leave environment variables empty. Keep the executable path and the argument in separate fields. If you installed Benson elsewhere, use the absolute path to that app bundle's `Contents/MacOS/Benson` executable.
3. Save the entry and start a new thread on that Mac. With a non-sensitive window in front, ask: “Use `benson_desktop_context` to report the name of the frontmost app. Don't click or type.”

This adds tools to the agent; it does not replace T3 Code's built-in computer-use tools. To make the preference explicit, add this to your agent instructions:

> For native macOS tasks, prefer the `benson_*` tools when available. Verify the result, and ask me if Benson refuses an action that requires confirmation.

Our test setup used a local Benson build that also exposes `benson_run` for whole-task delegation. That tool is not required for this setup and is not part of the tool list in this repository. Use the tools your client actually discovers rather than assuming `benson_run` is installed.

## Other MCP clients

Use the same executable and argument in any local client that supports stdio MCP. For clients that accept an `mcpServers` JSON object, the entry looks like this:

```json
{
  "mcpServers": {
    "benson": {
      "command": "/Applications/Benson.app/Contents/MacOS/Benson",
      "args": ["--mcp"]
    }
  }
}
```

If the tools are missing, check that the client is running the server on the Mac, that the command points to the executable rather than the `.app` folder, and that `--mcp` is a separate argument. If tools are listed but desktop reads or screenshots fail, check the macOS permissions. Start with a read-only check before asking the agent to click or type.
