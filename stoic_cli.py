"""
StoicLM — Rich CLI Interface
===============================
Beautiful terminal interface for interacting with the StoicLM ecosystem.
Supports session management, special commands, and streaming output.

Commands:
    /new        — Start a new session
    /profile    — View/edit user profile
    /memory     — View memory statistics and search
    /history    — View past sessions
    /agents     — View available agent capabilities
    /goal       — Submit a complex goal to the orchestrator
    /quit       — Exit StoicLM
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

# Rich imports for beautiful terminal output
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.markdown import Markdown
    from rich.prompt import Prompt
    from rich.text import Text
    from rich import box
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

sys.path.insert(0, str(Path(__file__).parent))


class StoicCLI:
    """
    Rich-powered CLI for the StoicLM ecosystem.
    
    Manages the interactive loop, routes commands, and formats output.
    
    Args:
        inference_engine: The LLM inference engine
        memory: MemoryManager instance
        orchestrator: Orchestrator instance
    """

    def __init__(
        self,
        inference_engine=None,
        memory=None,
        orchestrator=None,
        document_rag=None,
    ):
        self.engine = inference_engine
        self.memory = memory
        self.orchestrator = orchestrator
        self.document_rag = document_rag
        self.console = Console() if HAS_RICH else None
        self.running = False
        self.conversation_history: list[dict] = []

    def _print(self, text: str, style: str = "") -> None:
        """Print with Rich formatting if available, otherwise plain."""
        if self.console and HAS_RICH:
            self.console.print(text, style=style)
        else:
            print(text)

    def _print_panel(self, content: str, title: str = "", style: str = "blue") -> None:
        """Print content in a bordered panel."""
        if self.console and HAS_RICH:
            self.console.print(Panel(content, title=title, border_style=style))
        else:
            print(f"\n{'='*60}")
            if title:
                print(f"  {title}")
                print(f"{'='*60}")
            print(content)
            print(f"{'='*60}\n")

    def _print_banner(self) -> None:
        """Print the StoicLM startup banner."""
        banner = """
  ╔═══════════════════════════════════════════════════════╗
  ║                                                       ║
  ║   ███████╗████████╗ ██████╗ ██╗ ██████╗██╗     ███╗   ║
  ║   ██╔════╝╚══██╔══╝██╔═══██╗██║██╔════╝██║     ████╗  ║
  ║   ███████╗   ██║   ██║   ██║██║██║     ██║     ██╔██╗ ║
  ║   ╚════██║   ██║   ██║   ██║██║██║     ██║     ██║╚██╗║
  ║   ███████║   ██║   ╚██████╔╝██║╚██████╗███████╗██║ ██║║
  ║   ╚══════╝   ╚═╝    ╚═════╝ ╚═╝ ╚═════╝╚══════╝╚═╝ ╚═╝║
  ║                                                       ║
  ║   Truth-Seeking AI  •  Local  •  Autonomous           ║
  ╚═══════════════════════════════════════════════════════╝
        """
        self._print(banner, style="bold cyan")
        self._print("  Type a message to chat, or use /help for commands.\n", style="dim")

    def _handle_command(self, command: str) -> bool:
        """
        Handle slash commands.
        
        Returns True if the command was handled, False otherwise.
        """
        cmd = command.strip().lower()

        if cmd in ("/quit", "/exit", "/q"):
            self._shutdown()
            return True

        elif cmd == "/help":
            self._show_help()
            return True

        elif cmd == "/new":
            self._start_new_session()
            return True

        elif cmd == "/profile":
            self._show_profile()
            return True

        elif cmd == "/memory":
            self._show_memory_stats()
            return True

        elif cmd == "/history":
            self._show_history()
            return True

        elif cmd == "/agents":
            self._show_agents()
            return True

        elif cmd.startswith("/goal "):
            goal = command[6:].strip()
            if goal:
                self._process_goal(goal)
            else:
                self._print("Usage: /goal <your complex goal>", style="yellow")
            return True

        elif cmd.startswith("/ingest "):
            path = command[8:].strip()
            if path:
                self._ingest_document(path)
            else:
                self._print("Usage: /ingest <path/to/file.pdf>", style="yellow")
            return True

        return False

    def _show_help(self) -> None:
        """Display available commands."""
        if self.console and HAS_RICH:
            table = Table(title="StoicLM Commands", box=box.ROUNDED)
            table.add_column("Command", style="cyan")
            table.add_column("Description")
            table.add_row("/new", "Start a new chat session")
            table.add_row("/goal <text>", "Submit a complex goal to the multi-agent orchestrator")
            table.add_row("/ingest <path>", "Upload a PDF or TXT into the Document RAG knowledge base")
            table.add_row("/profile", "View your user profile")
            table.add_row("/memory", "View memory system statistics")
            table.add_row("/history", "View past chat sessions")
            table.add_row("/agents", "View agent system capabilities")
            table.add_row("/help", "Show this help message")
            table.add_row("/quit", "Exit StoicLM")
            self.console.print(table)
        else:
            print("\nCommands: /new, /goal <text>, /ingest <path>, /profile, /memory, /history, /agents, /help, /quit\n")

    def _start_new_session(self) -> None:
        """End current session and start a new one."""
        if self.memory:
            self.memory.end_session()
            self.memory.start_session()
        self.conversation_history = []
        self._print("\n  ✦ New session started.\n", style="green")

    def _show_profile(self) -> None:
        """Display the user's stored profile."""
        if not self.memory:
            self._print("  Memory system not initialized.", style="yellow")
            return

        profile = self.memory.get_profile()
        if self.console and HAS_RICH:
            for category, facts in profile.items():
                if not facts:
                    continue
                table = Table(title=category.replace("_", " ").title(), box=box.SIMPLE)
                table.add_column("Key", style="cyan")
                table.add_column("Value")
                table.add_column("Confidence", justify="right")
                for fact in facts:
                    conf = f"{fact['confidence']:.0%}"
                    table.add_row(fact["key"], fact["value"], conf)
                self.console.print(table)
        else:
            text = self.memory.profile.format_for_context()
            print(text)

    def _show_memory_stats(self) -> None:
        """Display memory system statistics."""
        if not self.memory:
            self._print("  Memory system not initialized.", style="yellow")
            return

        stats = self.memory.get_stats()
        self._print_panel(
            "\n".join(f"  {k}: {v}" for k, v in stats.items()),
            title="Memory Statistics",
            style="magenta",
        )

    def _show_history(self) -> None:
        """Display recent chat sessions."""
        if not self.memory:
            self._print("  Memory system not initialized.", style="yellow")
            return

        sessions = self.memory.timeline.get_recent_sessions(limit=10)
        if not sessions:
            self._print("  No previous sessions found.", style="dim")
            return

        if self.console and HAS_RICH:
            table = Table(title="Recent Sessions", box=box.ROUNDED)
            table.add_column("#", style="dim", width=3)
            table.add_column("Date", style="cyan", width=12)
            table.add_column("Title", width=40)
            table.add_column("Messages", justify="right", width=8)
            table.add_column("Status", width=8)
            for i, session in enumerate(sessions, 1):
                date = session["started_at"][:10]
                title = session.get("title", "Untitled")[:40]
                msgs = str(session.get("message_count", 0))
                status = "Active" if session.get("is_active") else "Done"
                table.add_row(str(i), date, title, msgs, status)
            self.console.print(table)
        else:
            for i, session in enumerate(sessions, 1):
                date = session["started_at"][:10]
                title = session.get("title", "Untitled")[:40]
                print(f"  {i}. [{date}] {title} ({session.get('message_count', 0)} msgs)")

    def _show_agents(self) -> None:
        """Display orchestrator capabilities."""
        info = {
            "Orchestrator": "Dynamic goal decomposition and task routing",
            "Worker Agents": "Spawned on-the-fly with specialized system prompts",
            "Critic Agent": "Reviews all worker outputs for quality",
            "Available Tools": "web_search, file_read, file_write, python_execute",
            "Max Workers": str(self.orchestrator.config.max_workers if self.orchestrator else "N/A"),
            "Max Iterations": str(self.orchestrator.config.max_worker_iterations if self.orchestrator else "N/A"),
        }
        self._print_panel(
            "\n".join(f"  {k}: {v}" for k, v in info.items()),
            title="Multi-Agent System",
            style="green",
        )

    def _process_goal(self, goal: str) -> None:
        """Submit a complex goal to the orchestrator."""
        if not self.orchestrator:
            self._print("  Orchestrator not initialized.", style="yellow")
            return

        self._print(f"\n  ⚡ Processing goal: {goal[:60]}...\n", style="bold yellow")
        result = self.orchestrator.process_goal(goal)

        # Display results
        if self.console and HAS_RICH:
            self.console.print(Markdown(result.final_output))
            self.console.print(
                f"\n  [dim]⏱ {result.total_time_seconds:.1f}s | "
                f"{result.total_llm_calls} LLM calls | "
                f"{len(result.worker_reports)} tasks[/dim]\n"
            )
        else:
            print(f"\n{result.final_output}\n")

    def _ingest_document(self, path_str: str) -> None:
        """Ingest a document into the RAG knowledge base."""
        if not self.document_rag:
            self._print("  Document RAG system not initialized.", style="yellow")
            return
            
        try:
            self._print(f"\n  📚 Ingesting {path_str}...", style="bold cyan")
            chunks = self.document_rag.ingest_file(path_str)
            self._print(f"  ✓ Successfully added {chunks} semantic chunks to the Knowledge Base.\n", style="bold green")
        except Exception as e:
            self._print(f"  ❌ Failed to ingest document: {e}\n", style="bold red")

    def _chat(self, user_message: str) -> None:
        """Process a regular chat message."""
        # Check for recall queries
        if self.memory:
            recall = self.memory.handle_user_message(user_message)
            if recall:
                self._print_response(recall)
                return

        # Ingest into memory
        if self.memory:
            self.memory.ingest_message("user", user_message)

        # Build conversation
        self.conversation_history.append({"role": "user", "content": user_message})

        # ── Dynamic Context Loading ──
        # Check if this is a simple query using the heuristic
        is_simple = False
        words = user_message.strip().split()
        if len(words) <= 4 or any(user_message.strip().lower().startswith(c) for c in ["who are you", "what are you", "how are you", "tell me a joke", "what is your name"]):
            is_simple = True

        system_context = ""
        if is_simple:
            # Skip massive memory load and anti-sycophancy rules for a huge speedup
            system_context = "You are StoicLM, a helpful AI. Respond concisely."
            skip_anti_sycophancy = True
        elif self.memory:
            system_context = self.memory.get_context_for_prompt()
            skip_anti_sycophancy = False
        else:
            skip_anti_sycophancy = False

        # Generate response
        if self.engine:
            response = ""
            if self.console and HAS_RICH:
                from rich.live import Live
                from rich.markdown import Markdown
                from rich.panel import Panel
                
                panel = Panel(Markdown(""), title="[bold]StoicLM[/bold]", border_style="cyan", padding=(1, 2))
                self.console.print()
                with Live(panel, console=self.console, refresh_per_second=15) as live:
                    stream = self.engine.chat_streaming(
                        self.conversation_history,
                        system_prompt=system_context if system_context else None,
                        skip_anti_sycophancy=skip_anti_sycophancy,
                    )
                    for token in stream:
                        response += token
                        live.update(Panel(Markdown(response), title="[bold]StoicLM[/bold]", border_style="cyan", padding=(1, 2)))
                self.console.print()
            else:
                stream = self.engine.chat_streaming(
                    self.conversation_history,
                    system_prompt=system_context if system_context else None,
                    skip_anti_sycophancy=skip_anti_sycophancy,
                )
                print("\nStoicLM: ", end="", flush=True)
                for token in stream:
                    response += token
                    print(token, end="", flush=True)
                print("\n")
        else:
            response = "[StoicLM] Inference engine not loaded. Load a model to chat."
            if self.console and HAS_RICH:
                self.console.print(response)
            else:
                print(response)

        # Store response
        self.conversation_history.append({"role": "assistant", "content": response})
        if self.memory:
            self.memory.ingest_message("assistant", response)

    def _print_response(self, response: str) -> None:
        """Format and print an assistant response."""
        if self.console and HAS_RICH:
            self.console.print()
            self.console.print(Panel(
                Markdown(response),
                title="[bold]StoicLM[/bold]",
                border_style="cyan",
                padding=(1, 2),
            ))
            self.console.print()
        else:
            print(f"\nStoicLM: {response}\n")

    def _evaluate_intent(self, user_input: str) -> bool:
        """
        Evaluate if the user input requires the Multi-Agent Orchestrator.
        Uses a fast heuristic for simple messages to avoid slow CPU context-swaps,
        falling back to a 0-temperature inference call for complex queries.
        """
        if not self.engine or not self.orchestrator:
            return False

        # ── Fast Heuristic (Saves ~20 seconds of CPU cache swapping) ──
        cleaned = user_input.strip().lower()
        words = cleaned.split()
        
        # If it's a very short message or a common greeting, it never needs the orchestrator
        if len(words) <= 4:
            return False
            
        common_conversational = ["who are you", "what are you", "how are you", "tell me a joke", "what is your name"]
        if any(cleaned.startswith(c) for c in common_conversational):
            return False
            
        prompt = (
            "You are an intent classifier. Determine if the following user request requires "
            "deep internet research, executing code, running multiple steps, or performing "
            "complex analysis (e.g. 'start a startup', 'market research', 'write a python script', 'analyze market').\n\n"
            "If it DOES require deep research or agents, reply ONLY with: YES\n"
            "If it is just a conversational chat or simple question (e.g. 'hi', 'how are you', 'explain quantum physics briefly'), reply ONLY with: NO\n\n"
            f"User request: {user_input}\n\nClassification (YES/NO):"
        )
        
        try:
            # We use a very low max_new_tokens and 0.0 temperature for strict classification
            result = self.engine.generate(prompt, max_new_tokens=5, temperature=0.0).strip().upper()
            return "YES" in result
        except Exception:
            return False

    def _shutdown(self) -> None:
        """Gracefully shutdown the CLI."""
        if self.memory:
            self.memory.end_session()
        self._print("\n  ✦ Session saved. Goodbye.\n", style="bold cyan")
        self.running = False

    def run(self) -> None:
        """Main interactive loop."""
        self.running = True
        self._print_banner()

        # Start a memory session
        if self.memory:
            self.memory.start_session()

        while self.running:
            try:
                if self.console and HAS_RICH:
                    user_input = Prompt.ask("[bold green]You[/bold green]")
                else:
                    user_input = input("You: ")

                if not user_input.strip():
                    continue

                # Check for slash commands
                if user_input.startswith("/"):
                    if self._handle_command(user_input):
                        continue

                # Auto-Routing Evaluation
                is_complex = False
                if self.engine and self.orchestrator:
                    if self.console and HAS_RICH:
                        with self.console.status("[bold magenta]Analyzing intent...[/bold magenta]", spinner="dots"):
                            is_complex = self._evaluate_intent(user_input)
                    else:
                        is_complex = self._evaluate_intent(user_input)
                        
                if is_complex:
                    if self.console and HAS_RICH:
                        self.console.print("\n  [dim italic]Auto-Router: Complex intent detected. Routing to Multi-Agent Orchestrator...[/dim italic]")
                    else:
                        print("\n  Auto-Router: Complex intent detected. Routing to Multi-Agent Orchestrator...")
                    self._process_goal(user_input)
                else:
                    # Regular chat
                    self._chat(user_input)

            except KeyboardInterrupt:
                self._shutdown()
            except EOFError:
                self._shutdown()
