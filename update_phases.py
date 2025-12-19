import re

filepath = '/home/nate/code/dev/pattern/motif_pattern_recognition.py'
with open(filepath, 'r') as f:
    content = f.read()

# Define mapping of methods to phases
phase_map = {
    'init_db': '1/4',
    'ray_connect': '1/4',
    'get_large_cap_symbols': '2/4',
    'run_distributed_motif_search': '2/4',
    'process_motifs': '3/4',
    'fast_to_sql': '3/4',
    'save_motifs': '3/4',
    'load_motifs': '3/4',
}

lines = content.splitlines()
current_phase = "Scan"

new_lines = []
for line in lines:
    # Check if we entered a new method
    m = re.match(r'^\s+def (\w+)\(', line)
    if m:
        method_name = m.group(1)
        if method_name in phase_map:
            current_phase = phase_map[method_name]
    
    # Replace "Scan" with current_phase in set_phase calls
    if 'self.tracker.set_phase("Scan"' in line:
        line = line.replace('"Scan"', f'"{current_phase}"')
    
    new_lines.append(line)

with open(filepath, 'w') as f:
    f.write("\n".join(new_lines) + "\n")
