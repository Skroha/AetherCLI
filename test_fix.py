from aethercli import agent

# Initialize a chat session
session = agent.ChatSession(persist_history=False)

prompts = [
    "hellow tomake ke banaise jano ?",
    "tumi ki ki kaj paro?",
    "2x + 5 = 15 hole x er man koto?",
    "kal dupur 2 tay amar DSA exam"
]

for p in prompts:
    print(f"--- User: {p} ---")
    reply = session.run_chat_sync(p)
    print(f"Aether: {reply[0]}\n")
