import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import threading
from openai import OpenAI
from qdrant_client import QdrantClient


# =========================================================
# MODEL LOADER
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
# HYBRID SCORER (STRICT LIBRARIAN CORE)
# =========================================================
def compute_score(query, text, vector_score):
    """
    Hybrid scoring:
    - vector similarity (Qdrant)
    - keyword overlap
    """

    query_tokens = set(query.lower().split())
    text_tokens = set(text.lower().split())

    # keyword overlap
    overlap = len(query_tokens.intersection(text_tokens))

    # normalize vector score (Qdrant may be -1 to 1 or 0-1 depending config)
    vector_score = float(vector_score)

    # weighted score
    final_score = (0.7 * vector_score) + (0.3 * overlap)

    return final_score


# =========================================================
# MAIN APP
# =========================================================
class SubtitleGUIv2:

    def __init__(self, root):

        self.root = root
        self.root.title("Subtitle QA System v2 (Strict Librarian)")
        self.root.geometry("1100x700")

        # ---------------- CONFIG ----------------
        self.api_base = tk.StringVar(value="http://localhost:1234/v1")
        self.timeout = tk.IntVar(value=7200)
        self.top_k = tk.IntVar(value=10)  # retrieve more first, then filter

        self.final_k = tk.IntVar(value=4)  # final chunks passed to LLM

        self.system_prompt = tk.StringVar(
            value=(
                "You are a strict QA system.\n"
                "Use ONLY provided context.\n"
                "Ignore irrelevant chunks.\n"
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
    # UI
    # =====================================================
    def build_ui(self):

        main = tk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True)

        # ---------------- CONFIG ----------------
        config = ttk.LabelFrame(main, text="CONFIG")
        main.add(config, width=420)

        ttk.Label(config, text="API Base").pack()
        ttk.Entry(config, textvariable=self.api_base).pack(fill=tk.X)

        ttk.Label(config, text="Timeout").pack()
        ttk.Entry(config, textvariable=self.timeout).pack(fill=tk.X)

        ttk.Label(config, text="Top K (initial)").pack()
        ttk.Entry(config, textvariable=self.top_k).pack(fill=tk.X)

        ttk.Label(config, text="Final K (after filtering)").pack()
        ttk.Entry(config, textvariable=self.final_k).pack(fill=tk.X)

        ttk.Label(config, text="System Prompt").pack()
        self.prompt_box = tk.Text(config, height=6, wrap=tk.WORD)
        self.prompt_box.pack(fill=tk.X)
        self.prompt_box.insert("1.0", self.system_prompt.get())

        ttk.Label(config, text="Embedding Model").pack()
        self.embed_dropdown = ttk.Combobox(config, textvariable=self.embed_model)
        self.embed_dropdown.pack(fill=tk.X)

        ttk.Label(config, text="Chat Model").pack()
        self.chat_dropdown = ttk.Combobox(config, textvariable=self.chat_model)
        self.chat_dropdown.pack(fill=tk.X)

        ttk.Button(config, text="Reload Models", command=self.load_models).pack()

        # ---------------- CHAT ----------------
        chat = ttk.LabelFrame(main, text="CHAT")
        main.add(chat)

        self.chat_area = scrolledtext.ScrolledText(chat, wrap=tk.WORD, state="disabled")
        self.chat_area.pack(fill=tk.BOTH, expand=True)

        input_frame = tk.Frame(chat)
        input_frame.pack(fill=tk.X)

        self.input_box = tk.Entry(input_frame)
        self.input_box.pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Button(input_frame, text="Send", command=self.send_message).pack(side=tk.RIGHT)

    # =====================================================
    # LOAD MODELS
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
    # SEND MESSAGE
    # =====================================================
    def send_message(self):
        msg = self.input_box.get().strip()
        if not msg:
            return

        self.input_box.delete(0, tk.END)
        self.append_chat("USER", msg)

        threading.Thread(
            target=self.process_query,
            args=(msg,),
            daemon=True
        ).start()

    # =====================================================
    # STRICT RETRIEVAL PIPELINE
    # =====================================================
    def process_query(self, query):

        try:
            api = OpenAI(
                base_url=self.api_base.get(),
                api_key="not-needed",
                timeout=self.timeout.get()
            )

            # -------------------------
            # 1. EMBEDDING
            # -------------------------
            emb = api.embeddings.create(
                model=self.embed_model.get(),
                input=[query]
            ).data[0].embedding

            # -------------------------
            # 2. FETCH TOP K FROM QDRANT
            # -------------------------
            results = self.qdrant.query_points(
                collection_name="subtitles",
                query=emb,
                limit=self.top_k.get(),
                with_payload=True,
                with_vectors=False
            )

            scored = []

            for r in results.points:
                text = r.payload.get("text", "")
                source = r.payload.get("source", "")

                score = compute_score(
                    query,
                    text,
                    r.score if hasattr(r, "score") else 0
                )

                scored.append((score, source, text))

            # -------------------------
            # 3. RERANK (STRICT FILTER)
            # -------------------------
            scored.sort(reverse=True, key=lambda x: x[0])

            top_chunks = scored[: self.final_k.get()]

            if not top_chunks:
                self.append_chat("AI", "No relevant context found.")
                return

            context = ""
            files = []
            texts = []

            for i, (_, src, txt) in enumerate(top_chunks, 1):
                files.append(src)
                texts.append(txt)
                context += "[{}] FILE: {}\n{}\n\n".format(i, src, txt)

            # -------------------------
            # 4. LLM CALL
            # -------------------------
            prompt = self.prompt_box.get("1.0", tk.END).strip()
            prompt += "\n\nCONTEXT:\n" + context

            response = api.chat.completions.create(
                model=self.chat_model.get(),
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": query}
                ],
                temperature=0.2
            )

            answer = response.choices[0].message.content

            # -------------------------
            # 5. OUTPUT
            # -------------------------
            output = ""

            output += "ANSWER:\n"
            output += answer + "\n\n"

            output += "REFERENCES (FILES):\n"
            for f in sorted(set(files)):
                output += "- " + f + "\n"

            output += "\nREFERENCE TEXT:\n"
            for i, t in enumerate(texts, 1):
                output += "\n--- CHUNK {} ---\n{}\n".format(i, t)

            self.append_chat("AI", output)

        except Exception as e:
            self.append_chat("ERROR", str(e))

    # =====================================================
    # CHAT APPEND
    # =====================================================
    def append_chat(self, role, text):
        self.chat_area.config(state="normal")
        self.chat_area.insert(tk.END, "\n{}:\n{}\n".format(role, text))
        self.chat_area.config(state="disabled")
        self.chat_area.see(tk.END)


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = SubtitleGUIv2(root)
    root.mainloop()