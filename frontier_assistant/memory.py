class ConversationMemory:
    def __init__(self, max_turns=10):
        self.history = []  # List of dicts, e.g., [{"role": "user", "content": "..."}]
        self.max_turns = max_turns

    def add(self, role: str, content: str):
        """Adds a message to the memory, maintaining the sliding window."""
        self.history.append({"role": role, "content": content})
        # Keep the last max_turns * 2 messages (user + assistant per turn)
        if len(self.history) > self.max_turns * 2:
            self.history = self.history[-self.max_turns * 2:]

    def get_context(self, system_prompt: str) -> list:
        """Returns the formatted chat history prepended with a system prompt."""
        return [{"role": "system", "content": system_prompt}] + self.history

    def clear(self):
        """Clears all conversation history."""
        self.history = []
