#!/usr/bin/env python3
"""Generates ./data/stage3_logic.txt: arithmetic, sequences, comparisons,
copy/reverse, if-then logic and emotion templates, in the same
'User:' / 'AI:' format. Python is used only as an optional data feeder.
Usage: python gen_data.py [num_examples]  (default 20000)"""
import random, sys
random.seed(7)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
names = ["Ravi","Kumar","Anu","Meena","Sam","Raj","Priya","Arun","Divya","Tom"]
words = ["apple","tree","river","book","moon","stone","light","road","seed","bird","water","star"]
emotions = {
 "sad": ["I'm sorry you feel sad. Do you want to talk about it?","Sadness passes in time. What happened?"],
 "happy": ["That's great! What made you happy?","I'm glad to hear it. Tell me more."],
 "angry": ["Anger often points to something that matters. What happened?","Take a slow breath first. Then tell me what happened."],
 "afraid": ["Fear is natural. What are you afraid of?","You are not alone in this. What worries you most?"],
 "tired": ["You may need rest. Have you slept enough?","Be gentle with yourself. What made you so tired?"],
 "lonely": ["Loneliness is hard. Is there one person you can reach today?","I'm here to listen. What has been on your mind?"],
}
def ex_add():
    a,b=random.randint(0,99),random.randint(0,99); return f"What is {a} plus {b}?", f"{a} plus {b} is {a+b}."
def ex_sub():
    a,b=random.randint(0,99),random.randint(0,99); a,b=max(a,b),min(a,b); return f"What is {a} minus {b}?", f"{a} minus {b} is {a-b}."
def ex_mul():
    a,b=random.randint(1,12),random.randint(1,12); return f"What is {a} times {b}?", f"{a} times {b} is {a*b}."
def ex_div():
    b=random.randint(1,12); q=random.randint(1,12); return f"What is {b*q} divided by {b}?", f"{b*q} divided by {b} is {q}."
def ex_cmp():
    a,b=random.sample(range(0,200),2)
    return f"Which is bigger, {a} or {b}?", f"{max(a,b)} is bigger than {min(a,b)}."
def ex_seq():
    s=random.randint(0,20); d=random.randint(1,9); L=[s+d*i for i in range(4)]
    return f"Continue the pattern: {', '.join(map(str,L))}", f"The next number is {s+d*4}. The pattern adds {d} each time."
def ex_geo():
    s=random.randint(1,5); r=random.choice([2,3]); L=[s*r**i for i in range(4)]
    return f"Continue the pattern: {', '.join(map(str,L))}", f"The next number is {s*r**4}. The pattern multiplies by {r} each time."
def ex_count():
    a=random.randint(1,20); n=random.randint(3,6)
    return f"Count from {a} for {n} numbers.", ", ".join(str(a+i) for i in range(n))+"."
def ex_copy():
    w=" ".join(random.sample(words,3)); return f"Repeat this: {w}", f"{w}"
def ex_rev():
    w=random.choice(words); return f"Reverse the word: {w}", f"{w[::-1]}"
def ex_first():
    w=random.choice(words); return f"What is the first letter of {w}?", f"The first letter of {w} is {w[0]}."
def ex_len():
    w=random.choice(words); return f"How many letters are in {w}?", f"{w} has {len(w)} letters."
def ex_tall():
    x,y,z=random.sample(names,3)
    return f"{x} is taller than {y}. {y} is taller than {z}. Who is the tallest?", f"{x} is the tallest."
def ex_ifthen():
    x=random.choice(names); t=random.choice(["a student","a teacher","an artist"])
    return f"All {t.split()[1]}s are learning. {x} is {t}. Is {x} learning?", f"Yes, {x} is learning."
def ex_even():
    n=random.randint(0,99); return f"Is {n} even or odd?", f"{n} is {'even' if n%2==0 else 'odd'}."
def ex_emotion():
    e=random.choice(list(emotions)); return f"I feel {e}.", random.choice(emotions[e])
gens=[ex_add,ex_sub,ex_mul,ex_div,ex_cmp,ex_seq,ex_geo,ex_count,ex_copy,ex_rev,ex_first,ex_len,ex_tall,ex_ifthen,ex_even,ex_emotion]
with open("stage3_logic.txt","w",encoding="utf-8") as f:
    for _ in range(N):
        q,a=random.choice(gens)(); f.write(f"User: {q}\nAI: {a}\n\n")
print(f"wrote {N} examples to stage3_logic.txt")
