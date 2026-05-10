"""
Terminal UI — Rich-based chat interface with inline feedback collection.

Commands during chat:
  /feedback <rating> [text]  — rate last response explicitly
  /stats                     — show session + global stats
  /policy                    — show current system prompt
  /history                   — show policy version history
  /tools                     — list registered MCP tools
  /quit                      — end session and save episodic summary
"""

from __future__ import annotations

import sys
from typing import Optional

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.prompt import Prompt
    from rich.markdown import Markdown
    from rich.live import Live
    from rich import print as rprint
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

from agent import RLHFChatAgent


class TerminalUI:
    def __init__(self, agent: RLHFChatAgent):
        self.agent = agent
        self.console = Console() if HAS_RICH else None
        self._last_user: Optional[str] = None
        self._last_assistant: Optional[str] = None

    # ── Display Helpers ───────────────────────────────────────────────────────

    def _print(self, text: str, style: str = "") -> None:
        if HAS_RICH:
            self.console.print(text, style=style)
        else:
            print(text)

    def _print_panel(self, content: str, title: str, border_style: str = "blue") -> None:
        if HAS_RICH:
            self.console.print(Panel(Markdown(content), title=title, border_style=border_style))
        else:
            print(f"\n--- {title} ---\n{content}\n")

    def _print_response(self, text: str) -> None:
        if HAS_RICH:
            self.console.print(Panel(Markdown(text), title="[bold cyan]Assistant[/bold cyan]", border_style="cyan"))
        else:
            print(f"\nAssistant: {text}\n")

    def _prompt_user(self) -> str:
        if HAS_RICH:
            return Prompt.ask("[bold green]You[/bold green]")
        return input("You: ").strip()

    def _prompt_feedback(self) -> Optional[str]:
        if HAS_RICH:
            raw = Prompt.ask(
                "[dim]Rate this response? (1-5, optional note) or press Enter to skip[/dim]",
                default="",
            )
        else:
            raw = input("Rate (1-5 or Enter to skip): ").strip()
        return raw.strip() if raw.strip() else None

    # ── Command Handlers ──────────────────────────────────────────────────────

    def _cmd_stats(self) -> None:
        s = self.agent.stats
        if HAS_RICH:
            t = Table(title="Session & Global Stats", show_header=True, header_style="bold magenta")
            t.add_column("Metric", style="cyan")
            t.add_column("Value", style="white")
            t.add_row("Session ID", s["session_id"][:16] + "...")
            t.add_row("Turns", str(s["turns"]))
            t.add_row("Session Avg Reward", f"{s['session_avg_reward']:.2f}/5" if s["session_avg_reward"] else "N/A")
            t.add_row("Policy Version", str(s["policy_version"]))
            g = s["global"]
            t.add_row("Total Interactions", str(g["total_interactions"]))
            t.add_row("Global Avg Reward", f"{g['avg_reward']:.2f}/5" if g["avg_reward"] else "N/A")
            t.add_row("Sessions", str(g["sessions"]))
            t.add_row("Preferences Learned", str(g["preferences_learned"]))
            t.add_row("Corrections Given", str(g["corrections_given"]))
            t.add_row("Expected Improvement", f"{s['expected_improvement']:+.3f}")
            self.console.print(t)
        else:
            for k, v in s.items():
                print(f"  {k}: {v}")

    def _cmd_policy(self) -> None:
        prompt = self.agent.lt.current_policy() or "(default)"
        self._print_panel(prompt, "Current System Prompt", border_style="yellow")

    def _cmd_history(self) -> None:
        history = self.agent.lt.policy_history(limit=5)
        if HAS_RICH:
            t = Table(title="Policy Version History", show_header=True, header_style="bold yellow")
            t.add_column("Ver", style="cyan", width=5)
            t.add_column("Interactions At", width=14)
            t.add_column("Avg Reward Before", width=18)
            t.add_column("Rationale")
            for h in history:
                t.add_row(
                    str(h["version"]),
                    str(h["interactions_seen"]),
                    f"{h['avg_reward_before']:.2f}" if h["avg_reward_before"] else "—",
                    (h["rationale"] or "")[:80],
                )
            self.console.print(t)
        else:
            for h in history:
                print(f"  v{h['version']}: {h['rationale']}")

    def _cmd_tools(self) -> None:
        tools = self.agent.mcp_tools
        if not tools:
            self._print("[dim]No MCP tools registered.[/dim]" if HAS_RICH else "No MCP tools registered.")
            return
        if HAS_RICH:
            t = Table(title="Registered MCP Tools", header_style="bold blue")
            t.add_column("Name", style="cyan")
            t.add_column("Description")
            for tool in tools:
                t.add_row(tool.get("name", "?"), tool.get("description", ""))
            self.console.print(t)
        else:
            for tool in tools:
                print(f"  {tool.get('name')}: {tool.get('description', '')}")

    def _handle_command(self, cmd: str) -> bool:
        """Returns True if input was a command (don't send to LLM)."""
        parts = cmd.strip().split(None, 1)
        name = parts[0].lower()

        if name in ("/quit", "/exit", "/q"):
            self._end_session()
            sys.exit(0)
        elif name == "/stats":
            self._cmd_stats()
        elif name == "/policy":
            self._cmd_policy()
        elif name == "/history":
            self._cmd_history()
        elif name == "/tools":
            self._cmd_tools()
        elif name == "/feedback" and len(parts) > 1:
            if self._last_user and self._last_assistant:
                fb = self.agent.apply_feedback(parts[1], self._last_user, self._last_assistant)
                self._print(f"[green]Feedback recorded: {fb}[/green]" if HAS_RICH else f"Feedback: {fb}")
            else:
                self._print("No previous response to rate.")
        elif name == "/help":
            self._print_help()
        else:
            return False
        return True

    def _print_help(self) -> None:
        help_text = (
            "/feedback <1-5> [note]  — rate last response\n"
            "/stats                  — show session and global stats\n"
            "/policy                 — show current system prompt\n"
            "/history                — show policy version history\n"
            "/tools                  — list registered MCP tools\n"
            "/quit                   — end session and save memory"
        )
        self._print_panel(help_text, "Commands", border_style="green")

    # ── Session Management ────────────────────────────────────────────────────

    def _end_session(self) -> None:
        self._print("\n[bold yellow]Saving session to memory...[/bold yellow]" if HAS_RICH else "\nSaving session...")
        summary = self.agent.end_session()
        if summary:
            topics = summary.get("topics", [])
            quality = summary.get("overall_session_quality", "")
            msg = f"Session saved. Topics: {', '.join(topics[:3])}. Quality: {quality}"
            self._print(f"[green]{msg}[/green]" if HAS_RICH else msg)
        else:
            self._print("[dim]No rated interactions to summarize.[/dim]" if HAS_RICH else "No rated turns to summarize.")

    # ── Main Loop ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        if HAS_RICH:
            self.console.print(
                Panel(
                    "[bold cyan]RLHF Chat Agent[/bold cyan]\n"
                    "[dim]Learns from your feedback — type /help for commands, /quit to exit[/dim]\n"
                    f"[dim]Policy v{self.agent.lt.policy_version()} | "
                    f"Session: {self.agent.st.session_id[:12]}...[/dim]",
                    border_style="cyan",
                )
            )
        else:
            print("RLHF Chat Agent — type /help for commands, /quit to exit\n")

        while True:
            try:
                user_input = self._prompt_user()
            except (KeyboardInterrupt, EOFError):
                self._end_session()
                break

            if not user_input:
                continue

            if user_input.startswith("/"):
                self._handle_command(user_input)
                continue

            # Check for implicit feedback from this message about the previous response
            if self._last_user and self._last_assistant:
                implicit = self.agent.check_implicit_feedback(
                    user_input, self._last_user, self._last_assistant
                )
                if implicit and implicit.reward != 3.0:
                    signal = "positive" if implicit.is_positive else "negative"
                    msg = f"[dim](Implicit {signal} feedback inferred: {implicit.reward}/5)[/dim]"
                    self._print(msg if HAS_RICH else msg.replace("[dim]", "").replace("[/dim]", ""))

            # Generate response
            if HAS_RICH:
                with self.console.status("[cyan]Thinking...[/cyan]"):
                    response = self.agent.chat(user_input)
            else:
                print("Thinking...")
                response = self.agent.chat(user_input)

            self._last_user = user_input
            self._last_assistant = response

            self._print_response(response)

            # Prompt for explicit feedback
            raw_fb = self._prompt_feedback()
            if raw_fb:
                fb = self.agent.apply_feedback(raw_fb, user_input, response)
                indicator = "★" * int(fb.reward) + "☆" * (5 - int(fb.reward))
                msg = f"[green]{indicator} ({fb.reward}/5)[/green]"
                self._print(msg if HAS_RICH else f"Rated: {indicator}")
