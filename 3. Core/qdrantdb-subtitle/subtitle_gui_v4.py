import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import threading
from openai import OpenAI
from qdrant_client import QdrantClient


# =========================================================
# MODEL LIST
# =========================================================
def get_models(api_base, timeout):
    client = OpenAI(base_url=api_base, api_key="not-needed", timeout=timeout)
    models = client.models.list()

    embed_models = []
    chat_models = []

    for m in models.data:
        if "embed" in m.id.lower():
            embed_models.append(m.id)
        else:
            chat_models.append(m.id)

    return embed_models, chat_models


# =========================================================
# LLM RELEVANCE JUDGE (CORE OF V3)
# =========================================================
def is_relevant(client, model, query, chunk):
    prompt = f"""
You are a STRICT context selector for question answering.

Your job is NOT to find related information.

Your job is ONLY to select chunks that are ESSENTIAL to directly answer the question.

Rules:
- Return ONLY YES or NO
- YES only if the chunk contains the direct answer or necessary explanation
- NO if it is background, related topic, or same domain information
- Be extremely strict
- Prefer missing information over including extra context

Question:
{query}

Chunk:
{chunk}
""".strip()

    try:
        res = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        answer = res.choices[0].message.content.strip().upper()
        return "YES" in answer
    except:
        return False


# =========================================================
# MAIN APP
# =========================================================
class SubtitleGUIv3:

    def __init__(self, root):

        self.root = root
        self.root.title("Subtitle QA System v3 (Strict Librarian)")
        self.root.geometry("1100x700")

        # ---------------- CONFIG ----------------
        self.api_base = tk.StringVar(value="http://localhost:1234/v1")
        self.timeout = tk.IntVar(value=7200)

        self.top_k = tk.IntVar(value=10)
        self.final_k = tk.IntVar(value=4)

        self.system_prompt = tk.StringVar(
            value=(
                "You are a strict QA system.\n"
                "Use ONLY relevant context.\n"
                "If context is insufficient, say so."
            )
        )

        self.embed_model = tk.StringVar()
        self.chat_model = tk.StringVar()

        self.qdrant = QdrantClient(path="./qdrant_data")

        # ---------------- UI ----------------
        self.build_ui()
        self.load_models()

    # =====================================================
    def build_ui(self):

        main = tk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True)

        # CONFIG
        config = ttk.LabelFrame(main, text="CONFIG")
        main.add(config, width=420)

        ttk.Label(config, text="API Base").pack()
        ttk.Entry(config, textvariable=self.api_base).pack(fill=tk.X)

        ttk.Label(config, text="Top K").pack()
        ttk.Entry(config, textvariable=self.top_k).pack(fill=tk.X)

        ttk.Label(config, text="Final K").pack()
        ttk.Entry(config, textvariable=self.final_k).pack(fill=tk.X)

        ttk.Label(config, text="System Prompt").pack()
        self.prompt_box = tk.Text(config, height=6)
        self.prompt_box.pack(fill=tk.X)
        self.prompt_box.insert("1.0", self.system_prompt.get())

        ttk.Label(config, text="Embedding Model").pack()
        self.embed_dropdown = ttk.Combobox(config, textvariable=self.embed_model)
        self.embed_dropdown.pack(fill=tk.X)

        ttk.Label(config, text="Chat Model").pack()
        self.chat_dropdown = ttk.Combobox(config, textvariable=self.chat_model)
        self.chat_dropdown.pack(fill=tk.X)

        ttk.Button(config, text="Reload Models", command=self.load_models).pack()

        # CHAT
        chat = ttk.LabelFrame(main, text="CHAT")
        main.add(chat)

        self.chat_area = scrolledtext.ScrolledText(chat, state="disabled", wrap=tk.WORD)
        self.chat_area.pack(fill=tk.BOTH, expand=True)

        frame = tk.Frame(chat)
        frame.pack(fill=tk.X)

        self.input_box = tk.Entry(frame)
        self.input_box.pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Button(frame, text="Send", command=self.send_message).pack(side=tk.RIGHT)

    # =====================================================
    def load_models(self):
        try:
            embed, chat = get_models(self.api_base.get(), self.timeout.get())

            self.embed_dropdown["values"] = embed
            self.chat_dropdown["values"] = chat

            if embed:
                self.embed_model.set(embed[0])
            if chat:
                self.chat_model.set(chat[0])

        except Exception as e:
            messagebox.showerror("Error", str(e))

    # =====================================================
    def send_message(self):
        msg = self.input_box.get().strip()
        if not msg:
            return

        self.input_box.delete(0, tk.END)
        self.append("USER", msg)

        threading.Thread(target=self.process, args=(msg,), daemon=True).start()

    # =====================================================
    # V3 PIPELINE
    # =====================================================
    def process(self, query):

        try:
            client = OpenAI(
                base_url=self.api_base.get(),
                api_key="not-needed",
                timeout=self.timeout.get()
            )

            # 1. embed query
            emb = client.embeddings.create(
                model=self.embed_model.get(),
                input=[query]
            ).data[0].embedding

            # 2. qdrant search
            results = self.qdrant.query_points(
                collection_name="subtitles",
                query=emb,
                limit=self.top_k.get(),
                with_payload=True
            )

            raw_chunks = []
            for r in results.points:
                raw_chunks.append({
                    "score": r.score,
                    "text": r.payload.get("text", ""),
                    "source": r.payload.get("source", "")
                })

            # 3. LLM RE-RANKING (STRICT FILTER)
            filtered = []

            for item in raw_chunks:
                ok = is_relevant(
                    client,
                    self.chat_model.get(),
                    query,
                    item["text"]
                )

                if ok:
                    filtered.append(item)

                if len(filtered) >= self.final_k.get():
                    break

            if not filtered:
                self.append("AI", "No relevant context found.")
                return

            # 4. build context
            context = ""
            files = []

            for i, c in enumerate(filtered, 1):
                files.append(c["source"])
                context += f"[{i}] FILE: {c['source']}\n{c['text']}\n\n"

            # 5. final answer
            system = self.prompt_box.get("1.0", tk.END)

            response = client.chat.completions.create(
                model=self.chat_model.get(),
                messages=[
                    {"role": "system", "content": system + "\n\nCONTEXT:\n" + context},
                    {"role": "user", "content": query}
                ],
                temperature=0.2
            )

            answer = response.choices[0].message.content

            output = "ANSWER:\n" + answer + "\n\n"
            output += "REFERENCES:\n" + "\n".join(set(files))
            output += "\n\nREFERENCE TEXT:\n"

            for i, c in enumerate(filtered, 1):
                output += f"\n--- CHUNK {i} ---\n{c['text']}\n"

            self.append("AI", output)

        except Exception as e:
            self.append("ERROR", str(e))

    # =====================================================
    def append(self, role, text):
        self.chat_area.config(state="normal")
        self.chat_area.insert(tk.END, f"\n{role}:\n{text}\n")
        self.chat_area.config(state="disabled")
        self.chat_area.see(tk.END)


# =========================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = SubtitleGUIv3(root)
    root.mainloop()