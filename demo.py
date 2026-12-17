"""Demo: the whole story in one run — a frozen reference that prefers
the old desk's labels on shifted phrases, DPO policies trained at five
betas, and what each beta bought (preference accuracy, reward margin)
and cost (KL drift on the label distribution, source accuracy)."""
from cli import cmd_run

if __name__ == "__main__":
    print("DPO loss mechanics, from scratch in numpy: preference pairs")
    print("over a tiny classifier's label distribution, a frozen")
    print("reference, and a beta sweep that prices the drift.\n")
    cmd_run()
