import csv
import random
import os

random.seed(42)

# ─── Sample dialogue templates ──────────────────────────────────
TOPICS = {
    'STEM-Computing': [
        ("What is a Python function?", 
         "A Python function is a reusable block of code that performs a specific task.\n\n1. Define using `def` keyword\n2. Specify parameters in parentheses\n3. Return values using `return`\n\n```python\ndef greet(name):\n    return f'Hello, {name}!'\n\nprint(greet('Alice'))\n```\n\nFunctions help organize code, avoid repetition, and improve readability. You can also use default parameters, keyword arguments, and variable-length argument lists.\n\n4. Use lambda expressions for short functions\n5. Apply decorators to extend functionality\n6. Document with docstrings for clarity"),
        ("How does a for loop work in Python?",
         "A for loop in Python iterates over a sequence:\n\n1. Define the iterable (list, tuple, range)\n2. Loop variable takes each value\n3. Execute the indented block\n\n```python\nfor item in [1, 2, 3]:\n    print(item)\n```\n\nYou can use range(), enumerate(), zip() for advanced iteration. Loops are essential for processing collections, performing repetitive tasks, and implementing algorithms."),
        ("Explain object-oriented programming.",
         "Object-Oriented Programming (OOP) is a paradigm based on objects.\n\n1. Encapsulation: bundling data and methods\n2. Inheritance: deriving new classes from existing ones\n3. Polymorphism: same interface, different implementations\n4. Abstraction: hiding complex details\n\n```python\nclass Animal:\n    def __init__(self, name):\n        self.name = name\n    def speak(self):\n        pass\n\nclass Dog(Animal):\n    def speak(self):\n        return 'Woof!'\n```\n\nOOP improves code reusability, scalability, and maintainability."),
    ],
    'STEM-Mathematics': [
        ("What is the Pythagorean theorem?",
         "The Pythagorean theorem states that in a right-angled triangle, the square of the hypotenuse equals the sum of squares of the other two sides.\n\n1. Formula: a^2 + b^2 = c^2\n2. Applies only to right triangles\n3. Used in distance calculations\n4. Foundation of Euclidean geometry\n\nExample: If a=3 and b=4, then c=5. This theorem has applications in architecture, navigation, physics, and computer graphics."),
        ("Explain derivatives in calculus.",
         "A derivative measures the rate of change of a function.\n\n1. Definition: limit of (f(x+h)-f(x))/h as h approaches 0\n2. Geometric meaning: slope of tangent line\n3. Power rule: d/dx(x^n) = n*x^(n-1)\n4. Chain rule: d/dx(f(g(x))) = f'(g(x)) * g'(x)\n5. Applications: optimization, physics, economics"),
    ],
    'Language-Arts': [
        ("How do I write a good essay?",
         "Writing a good essay involves several steps:\n\n1. Understand the prompt clearly\n2. Brainstorm ideas and create an outline\n3. Write a compelling thesis statement\n4. Develop body paragraphs with evidence\n5. Conclude by reinforcing your argument\n\nUse clear topic sentences, varied vocabulary, and proper transitions. Always proofread for grammar, spelling, and coherence. Strong essays balance argument with evidence and engage the reader through vivid examples and logical structure."),
        ("What are metaphors and similes?",
         "Metaphors and similes are figurative language devices:\n\n1. Simile: compares using 'like' or 'as' (e.g., 'brave as a lion')\n2. Metaphor: direct comparison without 'like'/'as' (e.g., 'time is money')\n3. Both enhance imagery and emotional impact\n4. Used in poetry, prose, and everyday speech\n\nMetaphors create deeper connections while similes provide clearer comparisons. Mastering both improves descriptive writing significantly."),
    ],
    'STEM-Science': [
        ("Explain photosynthesis.",
         "Photosynthesis is the process by which plants convert light energy into chemical energy.\n\n1. Location: chloroplasts (containing chlorophyll)\n2. Inputs: CO2, water, sunlight\n3. Outputs: glucose and oxygen\n4. Equation: 6CO2 + 6H2O + light -> C6H12O6 + 6O2\n5. Two stages: light reactions and Calvin cycle\n\nPhotosynthesis is essential for life on Earth, producing oxygen and forming the base of food chains."),
        ("How do atoms bond together?",
         "Atoms bond to achieve stable electron configurations.\n\n1. Ionic bonds: electrons transferred (e.g., NaCl)\n2. Covalent bonds: electrons shared (e.g., H2O)\n3. Metallic bonds: electrons delocalized\n4. Hydrogen bonds: weak attractions\n5. Van der Waals forces: temporary dipoles\n\nThe type of bond determines material properties like melting point, conductivity, and solubility."),
    ],
    'Social-Studies': [
        ("What caused World War II?",
         "Multiple factors led to World War II:\n\n1. Treaty of Versailles humiliation of Germany\n2. Rise of fascism (Hitler, Mussolini)\n3. Economic instability from Great Depression\n4. Failure of League of Nations\n5. German invasion of Poland in 1939\n\nThe war involved 30+ countries and reshaped global politics, ending with the atomic bombings of Japan and establishment of the United Nations."),
        ("Explain democracy.",
         "Democracy is government by the people. Key principles include free elections, individual rights, rule of law, and separation of powers. Citizens vote to choose representatives who make policy decisions on their behalf."),
    ],
    'General-Knowledge': [
        ("What is artificial intelligence?",
         "Artificial Intelligence (AI) is the simulation of human intelligence by machines. It includes learning, reasoning, problem-solving, perception, and language understanding. AI powers applications like virtual assistants, recommendation systems, autonomous vehicles, and medical diagnosis tools."),
        ("How do I stay healthy?",
         "Staying healthy involves balanced habits. Eat varied nutritious foods, exercise regularly, sleep 7-9 hours nightly, drink plenty of water, manage stress, and get regular medical check-ups."),
        ("What is climate change?",
         "Climate change refers to long-term shifts in temperatures and weather patterns. Human activities, especially burning fossil fuels, have accelerated warming since the 1800s, causing rising sea levels, extreme weather, and ecosystem disruption."),
        ("Tell me about the solar system.",
         "Our solar system contains the Sun and eight planets: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune. It also includes dwarf planets like Pluto, asteroids, comets, and moons. The Sun holds 99.86% of the system's mass."),
    ],
}


def make_conversation(question, answer, additional_turns=0):
    """Create a conversation dict-string in the expected format."""
    turns = [{'from': 'human', 'value': question}, {'from': 'gpt', 'value': answer}]
    
    follow_ups = [
        ("Can you give me an example?", "Sure! Here is a practical example to illustrate. The concept applies in many real-world scenarios where careful planning and step-by-step reasoning lead to better outcomes."),
        ("What are the benefits?", "There are several benefits: improved efficiency, better understanding, broader applications, and stronger foundational knowledge for future learning."),
        ("Why is this important?", "This is important because it forms a fundamental concept that connects to many other areas. Understanding it helps build a strong knowledge base."),
    ]
    
    for i in range(additional_turns):
        q, a = random.choice(follow_ups)
        turns.append({'from': 'human', 'value': q})
        turns.append({'from': 'gpt', 'value': a})
    
    # Format like the original dataset (newline-separated, no commas between dicts)
    formatted = '[' + '\n '.join(str(t) for t in turns) + ']'
    return formatted


def main():
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train.csv')
    n_per_topic = 50  # → 300 total rows
    
    rows = []
    for topic, examples in TOPICS.items():
        for _ in range(n_per_topic):
            q, a = random.choice(examples)
            extra = random.choice([0, 0, 1, 1, 2, 3])
            conv = make_conversation(q, a, extra)
            rows.append(conv)
    
    random.shuffle(rows)
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['conversations'])
        for row in rows:
            writer.writerow([row])
    
    print(f"Created sample dataset: {output_path}")
    print(f"Rows: {len(rows)}")
    print("\nYou can now run: python main.py")
    print("\nNote: For full research results, replace this with the Kaggle dataset.")
    print("See dataset/README.md for download instructions.")


if __name__ == '__main__':
    main()
