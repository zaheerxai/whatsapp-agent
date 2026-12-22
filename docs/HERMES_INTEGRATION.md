# Hermes specialist extension

Mojo remains the primary WhatsApp agent. Hermes is an optional specialist service invoked through the owner-only `hermes_task` tool; routine questions and existing Mojo tools continue through the current Mojo router.

## Local MOJO

Set these in the ignored local `.env`:

- `HERMES_API_URL=http://100.80.133.52:8642`
- `HERMES_API_KEY=<VPS API bearer key>`
- `HERMES_API_TIMEOUT_SECONDS=10`

The bridge allows plain HTTP only to loopback or Tailscale CGNAT. It disables inherited proxy configuration and allows an optional explicit loopback proxy only.

## Render connection

The Render build downloads a pinned Tailscale static release over HTTPS and verifies the archive against Tailscale's published SHA-256 checksum. `scripts/start_render.sh` starts `tailscaled` in userspace mode with an HTTP proxy bound only to `127.0.0.1:1055`. This requires no TUN device. Mojo starts even when the optional Tailscale connection is absent; Hermes simply remains unavailable until configured.

Create a **reusable, ephemeral, tagged** Tailscale auth key for `tag:mojo-render`. In the tailnet policy, add the tag owner using your existing policy conventions, then grant only this path:

```json
{
  "src": ["tag:mojo-render"],
  "dst": ["100.80.133.52"],
  "ip": ["tcp:8642"]
}
```

Do not open port 8642 publicly or add broad `*` grants. Keep the VPS's existing SSH/Tailscale arrangements unchanged.

Set these as Render Environment secrets manually in the Dashboard (never in Git or a chat):

- `TS_AUTHKEY`: the ephemeral tagged Tailscale auth key
- `HERMES_API_KEY`: the existing Hermes API bearer key

The Blueprint sets the non-secret `HERMES_API_URL` to `http://100.80.133.52:8642`.

## Available Hermes API scope

The connected profile currently exposes `web`, `skills`, `todo`, `memory`, and `mobile_device` toolsets. Run submission/status are enabled. `jobs_admin` is disabled, and no terminal/file/browser/delegation toolset is enabled. Mojo checks capabilities and does not claim those unavailable functions exist. Do not enable broad toolsets until the Hermes terminal is isolated in a sandbox.

## WhatsApp safety

Hermes tools are owner-only and 1:1 private-chat-only. Group chats and other users cannot invoke them. Scheduled-job management fails closed while `jobs_admin` is disabled; any jobs Hermes does create are local to Hermes and do not automatically send WhatsApp messages.
