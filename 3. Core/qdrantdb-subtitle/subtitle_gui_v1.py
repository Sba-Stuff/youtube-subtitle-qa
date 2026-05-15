import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import threading
from openai import OpenAI
from qdrant_client import QdrantClient


# -----------------------------
# LM Studio model loader
# -----------------------------
def get_models(api_base, timeout):
    client = OpenAI(
        base_url=api_base,
        api_key="not-needed",
        timeout=timeout
    )

    models = client.models.list()

    embed_models = []
    chat_models = []

    for m in models.data:
        if "embed" in m.id.lower():
            embed_models.append(m.id)
        else:
            chat_models.append(m.id)

    return embed_models, chat_models


# -----------------------------
# Main App
# -----------------------------
class SubtitleGUI:

    def __init__(self, root):

        self.root = root
        self.root.title("Subtitle QA System (Qdrant)")
        self.root.geometry("1100x700")

        # ---------------- CONFIG ----------------
        self.api_base = tk.StringVar(value="http://localhost:1234/v1")
        self.timeout = tk.IntVar(value=7200)
        self.top_k = tk.IntVar(value=8)

        self.system_prompt = tk.StringVar(
            value="Answer ONLY using the provided subtitle context. "
                  "If not found in subtitles, say 'Not found in subtitles'."
        )

        self.embed_model = tk.StringVar()
        self.chat_model = tk.StringVar()

        self.qdrant = QdrantClient(path="./qdrant_data")

        # ---------------- UI ----------------
        self.build_ui()
        self.load_models()

    # ---------------- UI Layout ----------------
    def build_ui(self):

        main = tk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True)

        # ================= CONFIG PANEL =================
        config = ttk.LabelFrame(main, text="CONFIG")
        main.add(config, width=420)

        ttk.Label(config, text="API Base").pack()
        ttk.Entry(config, textvariable=self.api_base).pack(fill=tk.X)

        ttk.Label(config, text="Timeout").pack()
        ttk.Entry(config, textvariable=self.timeout).pack(fill=tk.X)

        ttk.Label(config, text="Top K").pack()
        ttk.Entry(config, textvariable=self.top_k).pack(fill=tk.X)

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

        ttk.Button(config, text="Reload Models", command=self.load_models).pack(pady=5)

        # ================= CHAT PANEL =================
        chat = ttk.LabelFrame(main, text="CHAT")
        main.add(chat)

        self.chat_area = scrolledtext.ScrolledText(
            chat,
            wrap=tk.WORD,
            state="disabled"
        )
        self.chat_area.pack(fill=tk.BOTH, expand=True)

        input_frame = tk.Frame(chat)
        input_frame.pack(fill=tk.X)

        self.input_box = tk.Entry(input_frame)
        self.input_box.pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Button(
            input_frame,
            text="Send",
            command=self.send_message
        ).pack(side=tk.RIGHT)

    # ---------------- Load models ----------------
    def load_models(self):

        try:
            embed, chat = get_models(
                self.api_base.get(),
                self.timeout.get()
            )

            self.embed_dropdown["values"] = embed
            self.chat_dropdown["values"] = chat

            if embed:
                self.embed_model.set(embed[0])

            if chat:
                self.chat_model.set(chat[0])

        except Exception as e:
            messagebox.showerror("Error", str(e))

    # ---------------- Chat send ----------------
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

    # ---------------- Core RAG pipeline ----------------
    def process_query(self, query):

        try:
            api = OpenAI(
                base_url=self.api_base.get(),
                api_key="not-needed",
                timeout=self.timeout.get()
            )

            # embed query
            emb = api.embeddings.create(
                model=self.embed_model.get(),
                input=[query]
            ).data[0].embedding

            # search Qdrant
            results = self.qdrant.query_points(
                collection_name="subtitles",
                query=emb,
                limit=self.top_k.get(),
                with_payload=True
            )

            if not results.points:
                self.append_chat("AI", "No relevant subtitles found.")
                return

            context = ""
            files = []
            texts = []

            for i, r in enumerate(results.points, 1):

                p = r.payload
                src = p.get("source", "")
                txt = p.get("text", "")

                files.append(src)
                texts.append(txt)

                context += "[{}] FILE: {}\n{}\n\n".format(i, src, txt)

            prompt = (
                self.prompt_box.get("1.0", tk.END).strip()
                + "\n\nCONTEXT:\n"
                + context
            )

            response = api.chat.completions.create(
                model=self.chat_model.get(),
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": query}
                ],
                temperature=0.3
            )

            answer = response.choices[0].message.content

            # ---------------- OUTPUT ----------------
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

    # ---------------- Chat UI append ----------------
    def append_chat(self, role, text):

        self.chat_area.config(state="normal")
        self.chat_area.insert(tk.END, "\n{}:\n{}\n".format(role, text))
        self.chat_area.config(state="disabled")
        self.chat_area.see(tk.END)


# -----------------------------
# Run app
# -----------------------------
if __name__ == "__main__":

    root = tk.Tk()
    app = SubtitleGUI(root)
    root.mainloop()