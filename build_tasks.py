import json
import random

from datasets import load_dataset

N = 30  # tasks per category; raise later if time allows
random.seed(0)
tasks = []


def add(q, tools, a, atype):
    tasks.append({"id": len(tasks) + 1, "q": q, "tools": tools,
                  "a": a, "atype": atype})


# 1) Calculator: GSM8K
gsm = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=0)
for x in gsm.select(range(N)):
    ans = float(x["answer"].split("####")[-1].strip().replace(",", ""))
    add(x["question"], ["calculator"], ans, "num")

# 2) Wiki: TriviaQA (streamed, avoids a multi-GB download)
tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext",
                   split="validation", streaming=True)
for x in list(tqa.shuffle(seed=0, buffer_size=1000).take(N)):
    add(x["question"], ["search_wiki"], x["answer"]["aliases"], "text")

# 3) Weather: real cities + templates
CITIES = ["Berlin", "Lagos", "Lima", "Hanoi", "Reykjavik", "Nairobi",
          "Toronto", "Sydney", "Mumbai", "Cairo", "Santiago", "Oslo",
          "Bangkok", "Madrid", "Seoul", "Mexico City", "Warsaw", "Accra",
          "Dublin", "Manila", "Lisbon", "Denver", "Tbilisi", "Quito",
          "Helsinki", "Karachi", "Perth", "Vienna", "Havana", "Almaty"]
TEMPLATES = ["What's the temperature in {} right now?",
             "How warm or cold is it in {} at the moment?",
             "Tell me the current temperature in {}."]
for c in CITIES[:N]:
    add(random.choice(TEMPLATES).format(c), ["get_weather"], None, "w_temp")

# 4) Multi-tool: weather + calculator (answer computed from real output)
for c in random.sample(CITIES, 10):
    k = random.randint(2, 9)
    add(f"Take the current temperature in {c} in Celsius and multiply it "
        f"by {k}. Give the result.", ["get_weather", "calculator"], k,
        "w_mul")
for a, b in [random.sample(CITIES, 2) for _ in range(10)]:
    add(f"What is the difference in current temperature between {a} and "
        f"{b} in Celsius?", ["get_weather", "calculator"], None, "w_diff")

# 5) No tool needed
for q in ["Hi! How are you today?", "Tell me a short joke.",
          "What is your favourite colour?", "Say good morning in French.",
          "Translate 'thank you' into German.", "What is 2 + 2?",
          "Give me a synonym for 'happy'.", "Write a haiku about tea.",
          "What does 'AI' stand for?", "Spell the word 'banana' backwards."]:
    add(q, [], None, "none")

json.dump(tasks, open("tasks.json", "w"), indent=1)
print(f"Saved {len(tasks)} tasks")