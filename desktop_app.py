import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, ImageTk
import json, joblib, re
from pathlib import Path

MODEL_DIR = Path("experiment_results")
FRIDGE_PATH = Path("fridge.json")

# --- Загрузка модели ---
with open(MODEL_DIR / "class_names.json", encoding="utf-8") as f:
    class_names = json.load(f)

model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load(MODEL_DIR / "best_model.pth", map_location="cpu"))
model.eval()

recipe_db = joblib.load(MODEL_DIR / "recipe_db.pkl")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def normalize_ingredient(ing):
    ing = ing.lower()
    ing = re.sub(r'^[\d\s\/\.\,]+', '', ing)
    ing = re.sub(r'\b(cups?|c\.|tbsp\.?|tsp\.?|oz\.?|g\.?|kg\.?|ml\.?|l\.?|pounds?|lbs?\.?)\b', '', ing)
    ing = re.sub(r'[^\w\s]', '', ing).strip()
    return ' '.join(ing.split()[:2])

def load_fridge():
    if FRIDGE_PATH.exists():
        return json.loads(FRIDGE_PATH.read_text(encoding="utf-8"))
    return []

def save_fridge(items):
    FRIDGE_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

fridge = load_fridge()

# --- Окно ---
root = tk.Tk()
root.title("Fridge Recipes — Учёт продуктов")
root.geometry("800x650")

# Левая часть: картинка и предсказания
frame_left = tk.Frame(root)
frame_left.pack(side=tk.LEFT, padx=10, pady=10, fill=tk.BOTH, expand=True)

img_label = tk.Label(frame_left, text="Фото не выбрано", bg="lightgray", width=40, height=15)
img_label.pack()

pred_label = tk.Label(frame_left, text="", justify=tk.LEFT, font=("Consolas", 11))
pred_label.pack(pady=10)

def choose_image():
    path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png")])
    if not path:
        return
    try:
        image = Image.open(path).convert("RGB")
        image_resized = image.resize((300, 300))
        photo = ImageTk.PhotoImage(image_resized)
        img_label.config(image=photo, text="")
        img_label.image = photo

        x = transform(image).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
        top5_p, top5_i = torch.topk(probs, 5)
        lines = []
        for i in range(5):
            lines.append(f"{i+1}. {class_names[top5_i[i]]} — {top5_p[i].item()*100:.1f}%")
        pred_label.config(text="\n".join(lines))
    except Exception as e:
        messagebox.showerror("Ошибка", f"Не удалось обработать изображение:\n{e}")

btn_choose = tk.Button(frame_left, text="Выбрать фото", command=choose_image, font=("Arial", 12))
btn_choose.pack(pady=5)

# Правая часть: холодильник и рецепты
frame_right = tk.Frame(root)
frame_right.pack(side=tk.RIGHT, padx=10, pady=10, fill=tk.BOTH, expand=True)

tk.Label(frame_right, text="Холодильник:", font=("Arial", 12, "bold")).pack()
fridge_listbox = tk.Listbox(frame_right, height=10, width=35)
fridge_listbox.pack(pady=5)
for item in fridge:
    fridge_listbox.insert(tk.END, item)

def add_item():
    # Диалог выбора из предсказаний (или ручной ввод)
    win = tk.Toplevel(root)
    win.title("Добавить продукт")
    tk.Label(win, text="Название продукта:").pack(pady=5)
    entry = tk.Entry(win, width=30)
    entry.pack(padx=10)
    def confirm():
        val = entry.get().strip()
        if val:
            fridge.append(val)
            fridge_listbox.insert(tk.END, val)
            save_fridge(fridge)
            win.destroy()
    tk.Button(win, text="Добавить", command=confirm).pack(pady=10)

btn_add = tk.Button(frame_right, text="Добавить продукт", command=add_item)
btn_add.pack(pady=3)

def delete_item():
    sel = fridge_listbox.curselection()
    if not sel:
        return
    idx = sel[0]
    fridge.pop(idx)
    fridge_listbox.delete(idx)
    save_fridge(fridge)

btn_del = tk.Button(frame_right, text="Удалить выбранное", command=delete_item)
btn_del.pack(pady=3)

# Рецепты
tk.Label(frame_right, text="Рецепты:", font=("Arial", 12, "bold")).pack(pady=(15, 5))
recipes_text = tk.Text(frame_right, height=15, width=45, wrap=tk.WORD)
recipes_text.pack()

def find_recipes():
    user_set = set(normalize_ingredient(i) for i in fridge)
    results = []
    for r in recipe_db:
        m = len(user_set.intersection(r["ingredients"]))
        if m > 0:
            cov = m / max(1, len(r["ingredients"]))
            missing = list(set(r["ingredients"]) - user_set)[:10]
            results.append((r["title"], m, cov, missing, r.get("raw_ingredients", []), r.get("directions", [])))
    results.sort(key=lambda x: (x[1], x[2]), reverse=True)

    recipes_text.delete(1.0, tk.END)
    if not results:
        recipes_text.insert(tk.END, "Подходящих рецептов не найдено.")
        return
    for title, m, cov, missing, raw_ing, dirs in results[:5]:
        recipes_text.insert(tk.END, f"🍲 {title}\nСовпадений: {m} ({cov*100:.0f}%)\n")
        recipes_text.insert(tk.END, f"Ингредиенты: {', '.join(raw_ing)}\n")
        if missing:
            recipes_text.insert(tk.END, f"Не хватает: {', '.join(missing)}\n")
        if dirs:
            recipes_text.insert(tk.END, "Инструкция:\n")
            for step in dirs[:5]:
                recipes_text.insert(tk.END, f"  - {step}\n")
        recipes_text.insert(tk.END, "\n" + "-"*40 + "\n")

btn_find = tk.Button(frame_right, text="Найти рецепты", command=find_recipes, bg="#4CAF50", fg="white")
btn_find.pack(pady=5)

root.mainloop()