# Group 14 prototype (LiTS)

import csv
import importlib
import warnings
import sys
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent

# members and their code
MEMBERS = {
    "Muhammad Ghazi Alqubati": ("Tumour Approach 1", ROOT / "Algorithms", "Tumour_Approach1"),
    "Hamza Hussein Roble": ("Liver Approach 1", ROOT / "Algorithms", "Liver_Approach1"),
    "Md Ariful Islam": ("Liver Approach 2", ROOT / "Algorithms", "Liver_Approach2"),
    "Rakan Khalid A Alshaya": ("Tumour Approach 2", ROOT / "Algorithms", "Tumour_Approach2"),
}

# organs per member
ORGANS = {name: (["Tumour", "Liver"] if part.startswith("Tumour") else ["Liver"])
          for name, (part, _, _) in MEMBERS.items()}

# screen flips (Hamza, Ariful, Rakan)
# (flip up-down, flip left-right)
SCREEN_TURN = {
    9: (True, False), 10: (True, False), 12: (True, False), 24: (True, False), 25: (True, False),
    29: (True, False), 31: (True, False), 41: (True, False), 43: (True, False),
    85: (False, False), 86: (False, False), 87: (False, False), 89: (False, False),
    40: (True, False), 51: (True, False), 76: (True, True),
    90: (False, False), 118: (False, False), 124: (False, False),
}


def screen(mask_or_image, name):
    # turn for the screen
    flip_ud, flip_lr = SCREEN_TURN[int(name.split("_")[1])]
    out = np.asarray(mask_or_image).T
    if flip_ud:
        out = out[::-1, :]
    if flip_lr:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


# classifier results
CLASSIFICATION_FILE = ROOT / "Data" / "classification_results.csv"
CLASSIFIER_FILE = ROOT / "Data" / "group_classifier.joblib"

APP_IMAGES = {
    "Muhammad Ghazi Alqubati": ["case_56_slice_184", "case_56_slice_196", "case_56_slice_209",
                                "case_70_slice_270", "case_70_slice_273", "case_70_slice_275",
                                "case_82_slice_386", "case_82_slice_392", "case_82_slice_401",
                                "case_82_slice_409"],
}

VIEW = 300
RED = (228, 61, 61)
GREEN = (38, 178, 92)

# colours of the window
SIDE = "#1B232B"
VIEWER = "#121920"
CARD = "#1A222A"
HEAD = "#232E38"
LINE = "#34414D"
EMPTY = "#0B0F13"
ACCENT = "#11806F"
ACCENT_DOWN = "#0C6457"
OUTLINE = "#5B6A78"
OFF_TEXT = "#5F6B76"
TEXT = "#E9EEF2"
MUTED = "#93A3B1"
FIELD = "#232E38"
RED_HEX = "#E43D3D"
GREEN_HEX = "#26B25C"

# picture boxes
PANELS = {
    "ct": ("Original CT", "", "Pick an image and press Load"),
    "enhanced": ("Enhanced", "Phase 1", "Press Enhance"),
    "all": ("All organs overlay", "Phase 2", "Press Segment"),
    "this": ("Organ overlay", "Phase 2", "Press Segment"),
    "mask": ("Segmented mask", "Phase 2", "Press Segment"),
    "truth": ("Ground truth", "", "Press Ground truth"),
}


# calls to each member's code

def code(member):
    # import a member's module
    _, folder, module = MEMBERS[member]
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    return importlib.import_module(module)


def member_test_images(member):
    m = code(member)
    if member in APP_IMAGES:
        return APP_IMAGES[member]
    if member == "Muhammad Ghazi Alqubati":
        return m.muhammad_test_images()
    if member == "Hamza Hussein Roble":
        return m.hamza_test_images()
    if member == "Rakan Khalid A Alshaya":
        return m.rakan_test_images()
    return m.ariful_test_images()


def member_load(member, name):
    # 0-255 slice before filtering
    m = code(member)
    if member == "Muhammad Ghazi Alqubati":
        image = m.muhammad_load(name)["image"]
        return {"image": image, "input": image}
    if member == "Hamza Hussein Roble":
        image = m.hamza_load(name)["image"]
        return {"image": image, "input": image}
    if member == "Rakan Khalid A Alshaya":
        image = m.rakan_load(name)["image"]
        return {"image": image, "input": image}
    path = next(m.DATA_FOLDER.glob(f"*/CT/{name}.npy"))
    enhanced, _ = m.ariful_load(name)
    return {"image": m.normalize_ct(np.load(path)), "input": enhanced}


def member_enhance(member, name, data):
    # Phase 1 output
    m = code(member)
    if member == "Muhammad Ghazi Alqubati":
        return m.muhammad_enhance(data)
    if member == "Hamza Hussein Roble":
        return m.hamza_enhance(data)
    if member == "Rakan Khalid A Alshaya":
        return m.rakan_enhance(data)
    return data


FILTER_NAME = {"Muhammad Ghazi Alqubati": "median 9x9", "Hamza Hussein Roble": "Gaussian 9x9",
               "Md Ariful Islam": "Gaussian 5x5", "Rakan Khalid A Alshaya": "anisotropic 10"}


def member_segment(member, data):
    # predicted mask
    m = code(member)
    if member == "Muhammad Ghazi Alqubati":
        return m.muhammad_segment(data) > 0
    if member == "Hamza Hussein Roble":
        return m.hamza_segment(data) > 0
    if member == "Rakan Khalid A Alshaya":
        return m.rakan_segment(data) > 0
    return m.ariful_segment(data) > 0


def member_ground_truth(member, name):
    # ground truth mask
    m = code(member)
    if member == "Muhammad Ghazi Alqubati":
        return m.muhammad_load(name)["tumour"]
    if member == "Hamza Hussein Roble":
        return m.hamza_load(name)["liver"]
    if member == "Rakan Khalid A Alshaya":
        return m.rakan_load(name)["tumour"]
    return m.ariful_load(name)[1]


def member_liver_truth(member, name):
    # ground truth liver
    m = code(member)
    if member == "Muhammad Ghazi Alqubati":
        return m.muhammad_load(name)["liver"]
    return m.rakan_load(name)["liver"]


def member_all_organs(member, name, image):
    # masks for every organ
    if member == "Muhammad Ghazi Alqubati":
        m = code(member)
        s = m.muhammad_load(name)
        predicted = {"liver": m.muhammad_liver(image), "tumour": m.muhammad_segment(image)}
        truth = {"liver": s["liver"], "tumour": s["tumour"]}
        return predicted, truth
    if member == "Rakan Khalid A Alshaya":
        m = code(member)
        s = m.rakan_load(name)
        predicted = {"liver": m.rakan_liver(image), "tumour": m.rakan_segment(image)}
        truth = {"liver": s["liver"], "tumour": s["tumour"]}
        return predicted, truth
    return None


# helpers

def dice(pred, truth):
    pred, truth = pred.astype(bool), truth.astype(bool)
    total = pred.sum() + truth.sum()
    return 1.0 if total == 0 else 2 * (pred & truth).sum() / total


def overlay(image, predicted, truth):
    # red = ours, green = truth
    rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    for masks, colour in ((truth, GREEN), (predicted, RED)):
        for mask in masks:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, contours, -1, colour, 2, cv2.LINE_AA)
    return rgb


def to_photo(picture):
    # numpy to PhotoImage
    if picture.ndim == 2:
        picture = cv2.cvtColor(picture, cv2.COLOR_GRAY2RGB)
    picture = cv2.resize(picture, (VIEW, VIEW), interpolation=cv2.INTER_AREA)
    header = f"P6 {VIEW} {VIEW} 255 ".encode()
    return tk.PhotoImage(data=header + picture.astype(np.uint8).tobytes(), format="PPM")


def classification_rows():
    # classifier test results
    if not CLASSIFICATION_FILE.exists():
        return []
    with open(CLASSIFICATION_FILE) as f:
        return [(r["classifier"], *(f"{float(r[k]):.3f}" for k in ("accuracy", "f1", "recall")))
                for r in csv.DictReader(f)]


_classifier = {}


def classify(image, mask):
    # Phase 3: predict the class
    if not _classifier:
        import joblib
        if str(ROOT / "Algorithms") not in sys.path:
            sys.path.insert(0, str(ROOT / "Algorithms"))
        from group_features import extract
        _classifier.update(joblib.load(CLASSIFIER_FILE), extract=extract)
    c = _classifier
    features = c["extract"](image, mask)
    x = np.array([[features[name] for name in c["features"]]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        label = int(c["model"].predict(x)[0])
        chance = float(c["model"].predict_proba(x).max())
    return c["classes"][label], chance, c["name"]


# window

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        global VIEW
        wide, tall = self.winfo_screenwidth(), self.winfo_screenheight()
        self.small = tall < 1050
        other = 380 if self.small else 480
        VIEW = max(140, min(330, (tall - 90 - other) // 2, (wide - 440) // 3))

        self.title("IPPR Group 14 prototype - LiTS")
        self.configure(bg=VIEWER)
        self.resizable(False, False)
        self.loaded = []
        self.index = 0
        self.step = 0
        self.photos = {}
        self.blank = tk.PhotoImage(width=VIEW, height=VIEW)
        self.blank.put(EMPTY, to=(0, 0, VIEW, VIEW))

        self.make_fonts()
        self.make_styles()
        self.make_controls(rows=4 if self.small else 10)
        self.make_viewer()

        if len(MEMBERS) == 1:
            self.member.current(0)
            self.on_member()
        self.set_buttons()

    # building the window

    def make_fonts(self):
        have = set(tkfont.families(self))
        family = next((f for f in ("Segoe UI", "Helvetica Neue", "Noto Sans", "DejaVu Sans") if f in have),
                      tkfont.nametofont("TkDefaultFont").actual("family"))
        small = self.small
        self.f_text = tkfont.Font(family=family, size=10)
        self.f_small = tkfont.Font(family=family, size=9)
        self.f_small_bold = tkfont.Font(family=family, size=9, weight="bold")
        self.f_bold = tkfont.Font(family=family, size=10, weight="bold")
        self.f_label = tkfont.Font(family=family, size=11, weight="bold")
        self.f_card = tkfont.Font(family=family, size=11 if small else 12, weight="bold")
        self.f_title = tkfont.Font(family=family, size=14 if small else 17, weight="bold")
        self.f_class = tkfont.Font(family=family, size=18 if small else 22, weight="bold")
        self.f_number = tkfont.Font(family=family, size=22 if small else 34, weight="bold")
        self.option_add("*Font", self.f_text)
        # combobox list
        self.option_add("*TCombobox*Listbox.background", FIELD)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        self.option_add("*TCombobox*Listbox.selectForeground", "white")

    def make_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        pad = (12, 2 if self.small else 7)
        # step button styles
        style.configure("Step.TButton", background=SIDE, foreground=TEXT, font=self.f_label,
                        bordercolor=OUTLINE, lightcolor=SIDE, darkcolor=SIDE, borderwidth=1,
                        focusthickness=0, padding=pad, anchor="w")
        style.map("Step.TButton", background=[("disabled", SIDE), ("pressed", HEAD), ("active", HEAD)],
                  foreground=[("disabled", OFF_TEXT)], bordercolor=[("disabled", LINE)])
        style.configure("Done.TButton", background=ACCENT, foreground="white", font=self.f_label,
                        bordercolor=ACCENT, lightcolor=ACCENT, darkcolor=ACCENT, borderwidth=1,
                        focusthickness=0, padding=pad, anchor="w")
        style.map("Done.TButton", background=[("pressed", ACCENT_DOWN), ("active", ACCENT_DOWN)])
        style.configure("Move.TButton", background=SIDE, foreground=TEXT, font=self.f_bold,
                        bordercolor=OUTLINE, lightcolor=SIDE, darkcolor=SIDE, borderwidth=1,
                        focusthickness=0, padding=pad, anchor="center")
        style.map("Move.TButton", background=[("disabled", SIDE), ("pressed", HEAD), ("active", HEAD)],
                  foreground=[("disabled", OFF_TEXT)], bordercolor=[("disabled", LINE)])
        style.configure("TCombobox", fieldbackground=FIELD, background=FIELD, foreground=TEXT,
                        arrowcolor=TEXT, bordercolor=OUTLINE, lightcolor=FIELD, darkcolor=FIELD, padding=5)
        style.map("TCombobox", fieldbackground=[("readonly", FIELD), ("disabled", SIDE)],
                  foreground=[("readonly", TEXT), ("disabled", MUTED)],
                  selectbackground=[("readonly", FIELD)], selectforeground=[("readonly", TEXT)])
        style.configure("Vertical.TScrollbar", background=HEAD, troughcolor=FIELD, bordercolor=FIELD,
                        arrowcolor=MUTED, lightcolor=HEAD, darkcolor=HEAD)

    def make_controls(self, rows):
        side = tk.Frame(self, bg=SIDE, padx=18, pady=10 if self.small else 16)
        side.grid(row=0, column=0, sticky="ns")

        def label(text, font=None, colour=TEXT, **pack):
            w = tk.Label(side, text=text, bg=SIDE, fg=colour, font=font or self.f_text,
                         justify="left", anchor="w", wraplength=280)
            w.pack(anchor="w", fill="x", **pack)
            return w

        def rule():
            tk.Frame(side, bg=LINE, height=1).pack(fill="x", pady=(5, 6) if self.small else (8, 10))

        label("LiTS segmentation", self.f_title)
        label("IPPR Group 14 prototype", colour=MUTED)
        rule()

        label("Member", self.f_label)
        self.member = ttk.Combobox(side, values=list(MEMBERS), state="readonly", width=30)
        self.member.pack(anchor="w", fill="x", pady=(2, 4) if self.small else (4, 6))
        self.member.bind("<<ComboboxSelected>>", self.on_member)
        self.part = tk.Label(side, text="", bg=ACCENT, fg="white", font=self.f_label, padx=10, pady=3)
        self.part.pack(anchor="w", pady=(0, 4 if self.small else 8))

        label("Organ", self.f_label)
        self.organ = ttk.Combobox(side, values=["Tumour", "Liver"], state="disabled", width=30)
        self.organ.pack(anchor="w", fill="x", pady=(2, 4) if self.small else (4, 8))
        self.organ.bind("<<ComboboxSelected>>", lambda _event: self.refresh() if self.loaded else None)

        label("Test images", self.f_label)
        if not self.small:
            label("Pick one, or several to load a group", colour=MUTED)
        box = tk.Frame(side, bg=OUTLINE, padx=1, pady=1)
        box.pack(anchor="w", fill="x", pady=(2, 4) if self.small else (4, 8))
        self.images = tk.Listbox(box, height=rows, exportselection=False, selectmode="extended",
                                 bd=0, highlightthickness=0, activestyle="none", bg=FIELD, fg=TEXT,
                                 selectbackground=ACCENT, selectforeground="white")
        scroll = ttk.Scrollbar(box, command=self.images.yview)
        self.images.configure(yscrollcommand=scroll.set)
        self.images.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")
        self.images.bind("<<ListboxSelect>>", self.on_pick)

        label("Workflow", self.f_label, pady=(2, 4))
        # the four steps
        self.b_load = ttk.Button(side, text="1    Load", style="Step.TButton", command=self.on_load)
        self.b_enhance = ttk.Button(side, text="2    Enhance", style="Step.TButton", command=self.on_enhance)
        self.b_segment = ttk.Button(side, text="3    Segment", style="Step.TButton", command=self.on_segment)
        self.b_truth = ttk.Button(side, text="4    Ground truth", style="Step.TButton", command=self.on_truth)
        self.steps = (self.b_load, self.b_enhance, self.b_segment, self.b_truth)
        for b in self.steps:
            b.pack(fill="x", pady=2 if self.small else 3)

        move = tk.Frame(side, bg=SIDE)
        move.pack(fill="x", pady=(3, 0) if self.small else (6, 0))
        move.columnconfigure((0, 1), weight=1, uniform="move")
        self.b_prev = ttk.Button(move, text="Previous", style="Move.TButton", command=lambda: self.on_move(-1))
        self.b_next = ttk.Button(move, text="Next", style="Move.TButton", command=lambda: self.on_move(1))
        self.b_prev.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.b_next.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        rule()

        self.status = label("Pick a member.", colour=MUTED)
        self.dice_name = label("", self.f_label, pady=(4, 0))
        self.number = label("", self.f_number)
        self.mean = label("", colour=MUTED)

    def card(self, parent, title, tag):
        # picture card
        frame = tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=LINE)
        bar = tk.Frame(frame, bg=HEAD, padx=10, pady=5)
        bar.pack(fill="x")
        head = tk.Label(bar, text=title, bg=HEAD, fg=TEXT, font=self.f_card, anchor="w")
        head.pack(side="left")
        if tag:
            tk.Label(bar, text=tag, bg=HEAD, fg=MUTED, font=self.f_text).pack(side="right")
        return frame, head

    def make_viewer(self):
        viewer = tk.Frame(self, bg=VIEWER, padx=16, pady=8 if self.small else 14)
        viewer.grid(row=0, column=1, sticky="nsew")
        self.panels, self.titles = {}, {}
        for i, (key, (title, tag, hint)) in enumerate(PANELS.items()):
            frame, head = self.card(viewer, title, tag)
            frame.grid(row=i // 3, column=i % 3, padx=6, pady=4 if self.small else 6, sticky="nsew")
            viewer.columnconfigure(i % 3, uniform="cards")
            panel = tk.Label(frame, image=self.blank, text=hint, compound="center", bd=0,
                             bg=EMPTY, fg=MUTED, wraplength=VIEW - 20)
            panel.pack(padx=0, pady=0)
            self.panels[key], self.titles[key] = panel, head

        legend = tk.Frame(viewer, bg=VIEWER)
        legend.grid(row=2, column=0, columnspan=3, sticky="w", padx=8, pady=(2, 4) if self.small else (6, 8))
        for text, colour in (("Prediction (our segmentation)", RED_HEX), ("Ground truth", GREEN_HEX)):
            tk.Frame(legend, bg=colour, width=34, height=4).pack(side="left", padx=(0, 8))
            tk.Label(legend, text=text, bg=VIEWER, fg=TEXT, font=self.f_bold).pack(side="left", padx=(0, 26))

        # Phase 3 card
        phase3 = tk.Frame(viewer, bg=CARD, highlightthickness=1, highlightbackground=LINE, padx=16,
                          pady=6 if self.small else 10)
        phase3.grid(row=3, column=0, columnspan=3, sticky="ew", padx=6)
        mine = tk.Frame(phase3, bg=CARD)
        mine.grid(row=0, column=0, sticky="nw")
        tk.Label(mine, text="Phase 3", bg=CARD, fg=MUTED).pack(anchor="w")
        tk.Label(mine, text="Predicted class, this image", bg=CARD, fg=TEXT, font=self.f_card).pack(anchor="w")
        self.predicted = tk.Label(mine, text="-", bg=CARD, fg=TEXT, font=self.f_class, anchor="w")
        self.predicted.pack(anchor="w", pady=(2, 0))
        self.predicted_note = tk.Label(mine, text="", bg=CARD, fg=MUTED, justify="left", anchor="w")
        self.predicted_note.pack(anchor="w")
        tk.Frame(phase3, bg=LINE, width=1).grid(row=0, column=1, sticky="ns", padx=20)

        right = tk.Frame(phase3, bg=CARD)
        right.grid(row=0, column=2, sticky="nw")
        tk.Label(right, text="Group classification, test results", bg=CARD, fg=TEXT,
                 font=self.f_card).pack(anchor="w", pady=(0, 6))
        table = tk.Frame(right, bg=LINE, padx=1, pady=1)
        table.pack(anchor="w")
        rows = classification_rows()
        header = ("Classifier", "Accuracy", "F1", "Recall")
        if not rows:
            tk.Label(right, text=f"No results file yet ({CLASSIFICATION_FILE.relative_to(ROOT)})",
                     bg=CARD, fg=MUTED).pack(anchor="w")
        pad_y = 0 if self.small else 2
        for i, row in enumerate([header] + rows):
            bg = HEAD if i == 0 else CARD
            font = (self.f_bold if i <= 1 else self.f_text) if not self.small else \
                (self.f_small_bold if i <= 1 else self.f_small)
            colour = TEXT if i <= 1 else MUTED
            for j, text in enumerate(row):
                tk.Label(table, text=text, bg=bg, fg=colour, font=font, anchor="w" if j == 0 else "e",
                         padx=10, pady=pad_y).grid(row=i, column=j, sticky="we", pady=(0, 1))
        tk.Label(right, text="The first row is the classifier saved in Data/group_classifier.joblib.",
                 bg=CARD, fg=MUTED).pack(anchor="w", pady=(4, 0))

    # screen

    def show(self, key, picture, text=None):
        if picture is None:
            self.photos[key] = self.blank
            self.panels[key].configure(image=self.blank, text=text or PANELS[key][2])
        else:
            self.photos[key] = to_photo(picture)
            self.panels[key].configure(image=self.photos[key], text="")

    def say(self, text, dice_name="", number="", mean=""):
        self.status.configure(text=text)
        self.dice_name.configure(text=dice_name)
        self.number.configure(text=number)
        self.mean.configure(text=mean)
        self.update_idletasks()

    def set_buttons(self):
        def turn(button, on):
            button.state(["!disabled"] if on else ["disabled"])
        turn(self.b_load, bool(self.images.curselection()))
        for b in (self.b_enhance, self.b_segment, self.b_truth):
            turn(b, bool(self.loaded))
        turn(self.b_prev, len(self.loaded) > 1)
        turn(self.b_next, len(self.loaded) > 1)
        for number, b in enumerate(self.steps, 1):
            b.configure(style="Done.TButton" if number == self.step and self.loaded else "Step.TButton")

    def clear(self):
        self.loaded, self.index, self.step = [], 0, 0
        for key in PANELS:
            self.show(key, None)
        self.predicted.configure(text="-")
        self.predicted_note.configure(text="Press Segment")
        self.set_buttons()

    def liver_view(self):
        # tumour member showing liver
        return len(ORGANS[self.member.get()]) > 1 and self.organ.get() == "Liver"

    def chosen(self, item):
        # masks of the chosen organ
        if self.liver_view():
            return (item["all"][0]["liver"] if item.get("all") else None), item.get("truth_liver")
        return item.get("pred"), item.get("truth")

    def refresh(self):
        # draw the current image
        item = self.loaded[self.index]
        member = self.member.get()
        green = item.get("truth_on", False)
        pred, truth = self.chosen(item)
        # turn other members' slices
        turn = (lambda a: a) if member == "Muhammad Ghazi Alqubati" else (lambda a: screen(a, item["name"]))
        image = turn(item["image"])
        organ = self.organ.get().lower()
        self.titles["this"].configure(text=f"{organ.capitalize()} overlay")
        self.titles["truth"].configure(text=f"Ground truth ({organ})")
        self.show("ct", image)
        self.show("enhanced", turn(item["enhanced"]) if "enhanced" in item else None)
        self.show("truth", turn(truth).astype(np.uint8) * 255 if green and truth is not None else None)
        if "pred" not in item:
            self.show("mask", None)
            self.show("this", overlay(image, [], [turn(truth)]) if green else None)
            self.show("all", None)
        else:
            self.show("mask", turn(pred).astype(np.uint8) * 255)
            self.show("this", overlay(image, [turn(pred)], [turn(truth)] if green else []))
            if item["all"] is None:
                self.show("all", overlay(image, [turn(pred)], [turn(truth)] if green else []))
            else:
                all_pred, all_truth = item["all"]
                self.show("all", overlay(image, [turn(m) for m in all_pred.values()],
                                         [turn(m) for m in all_truth.values()] if green else []))

        where = f"Image {self.index + 1} of {len(self.loaded)}: {item['name']}"
        if "pred" not in item:
            self.predicted.configure(text="-")
            self.predicted_note.configure(text="Press Segment")
            self.say(where + "\nPress Segment.")
        else:
            label, chance, name = item["class"][organ]
            self.predicted.configure(text=label)
            self.predicted_note.configure(
                text=f"{name}, {chance:.0%} model probability\nfrom the 16 group features of the {organ} mask")
            done = [dice(*self.chosen(x)) for x in self.loaded if "pred" in x]
            mean = f"Mean {organ} Dice of the {len(done)} loaded images: {np.mean(done):.3f}" if len(done) > 1 else ""
            self.say(where, f"{organ.capitalize()} Dice", f"{dice(pred, truth):.3f}", mean)
        self.set_buttons()

    # buttons

    def on_member(self, _event=None):
        member = self.member.get()
        self.part.configure(text=MEMBERS[member][0])
        organs = ORGANS[member]
        self.organ.configure(values=organs, state="readonly" if len(organs) > 1 else "disabled")
        self.organ.set(organs[0])
        self.titles["all"].configure(text="All organs overlay" if len(organs) > 1 else "All organs (liver only)")
        self.titles["enhanced"].configure(text=f"Enhanced: {FILTER_NAME[member]}")
        self.images.delete(0, "end")
        self.clear()
        try:
            names = member_test_images(member)
        except ImportError as error:
            self.say(f"Cannot open {member}'s code: {error}. Run: pip install -r requirements.txt")
            return
        for name in names:
            self.images.insert("end", name)
        self.say(f"{self.images.size()} test images. Pick one or more and press Load.")

    def on_pick(self, _event=None):
        # new choice, clear old
        picked = [self.images.get(i) for i in self.images.curselection()]
        if self.loaded and picked != [x["name"] for x in self.loaded]:
            self.clear()
            self.say("Press Load for the new choice.")
        self.set_buttons()

    def on_load(self):
        picked = [self.images.get(i) for i in self.images.curselection()]
        if not picked:
            self.say("Pick a test image first.")
            return
        member = self.member.get()
        self.clear()
        self.loaded = [{"name": name, **member_load(member, name)} for name in picked]
        self.step = 1
        self.refresh()

    def enhance_all(self):
        member = self.member.get()
        for item in self.loaded:
            if "enhanced" not in item:
                item["enhanced"] = member_enhance(member, item["name"], item["input"])

    def on_enhance(self):
        if not self.loaded:
            self.say("Load an image first.")
            return
        self.enhance_all()
        self.step = 2
        self.refresh()

    def truth_all(self):
        member = self.member.get()
        for item in self.loaded:
            if "truth" not in item:
                item["truth"] = member_ground_truth(member, item["name"])
            if len(ORGANS[member]) > 1 and "truth_liver" not in item:
                item["truth_liver"] = member_liver_truth(member, item["name"])
            item["truth_on"] = True

    def on_segment(self):
        if not self.loaded:
            self.say("Load an image first.")
            return
        member = self.member.get()
        self.say("Segmenting...")
        self.configure(cursor="watch")
        self.update()
        self.enhance_all()
        for item in self.loaded:
            item["pred"] = member_segment(member, item["input"])
            item["all"] = member_all_organs(member, item["name"], item["image"])
            if item["all"] is not None:
                item["truth_liver"] = item["all"][1]["liver"]
            # Phase 3 for each organ
            masks = {"liver": item["all"][0]["liver"], "tumour": item["pred"]} if item["all"] else {"liver": item["pred"]}
            item["class"] = {organ: classify(item["image"], mask) for organ, mask in masks.items()}
        self.truth_all()
        self.configure(cursor="")
        self.step = 3
        self.refresh()

    def on_truth(self):
        if not self.loaded:
            self.say("Load an image first.")
            return
        self.truth_all()
        self.step = 4
        self.refresh()

    def on_move(self, step):
        if len(self.loaded) > 1:
            self.index = (self.index + step) % len(self.loaded)
            self.refresh()


if __name__ == "__main__":
    App().mainloop()
