

import re
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Configurazione
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
informations_folder = 'Informations'
plots_folder = 'Plots'
tables_folder = 'Tables'

# Costante per conversione: 8 array * 4 bytes = 32 bytes per carattere
BYTES_PER_CHAR = 32

def extract_size_bytes(csv_name):
    """Estrae dimensione in bytes dal nome file"""
    stem = Path(csv_name).stem
    match = re.search(r'(\d+)_bytes', stem)
    if match:
        return int(match.group(1))
    match = re.search(r'(\d+)', stem)
    return int(match.group(1)) if match else None

def bytes_to_ram_mb(file_bytes):
    """Converte file size in RAM occupation (MB)"""
    ram_bytes = file_bytes * BYTES_PER_CHAR
    return ram_bytes / (1024 * 1024)


#################

def collect_seq_data(opt_level):
    """Raccoglie dati CUDA e Sequential"""
    seq_path = Path(informations_folder) / 'SEQUENTIAL' / f'opt{opt_level}'
    
    data = {}
    
    # Sequential data
    if seq_path.exists():
        for csv_file in sorted(seq_path.glob('*.csv')):
            try:
                df = pd.read_csv(csv_file, delimiter=';')
                size = extract_size_bytes(csv_file)
                if size:
                    ram_mb = bytes_to_ram_mb(size)
                    if ram_mb not in data:
                        data[ram_mb] = {}
                    data[ram_mb]['Sequential'] = {
                        'ExecutionTime': df['ExecutionTime'].mean() if 'ExecutionTime' in df.columns else 0,
                        'CreationTime': df['CreationTime'].mean() if 'CreationTime' in df.columns else 0,
                        'TotalTime': df['TotalTime'].mean() if 'TotalTime' in df.columns else 0
                    }
            except:
                continue

    return data


####


def collect_omp_data(opt_level):
    """Raccoglie dati OpenMP per un livello di ottimizzazione"""
    base_path = Path(informations_folder) / 'OMP_SA' / 'ManberMyers_OMP' / f'opt{opt_level}'

    if not base_path.exists():
        return {}
    
    data = {}
    
    for thread_folder in sorted(base_path.glob('threads*')):
        num_threads = int(thread_folder.name.replace('threads', ''))
        
        for csv_file in thread_folder.glob('*.csv'):
            try:
                df = pd.read_csv(csv_file, delimiter=';')
                if 'ExecutionTime' not in df.columns:
                    continue
                    
                file_size = extract_size_bytes(csv_file.name)
                if file_size is None:
                    continue
                
                # Usa RAM occupation invece di file size
                ram_mb = bytes_to_ram_mb(file_size)
                
                if ram_mb not in data:
                    data[ram_mb] = {}
                
                data[ram_mb][num_threads] = {
                    'ExecutionTime': df['ExecutionTime'].mean() if 'ExecutionTime' in df.columns else 0,
                    'CreationTime': df['CreationTime'].mean() if 'CreationTime' in df.columns else 0,
                    'TotalTime': df['TotalTime'].mean() if 'TotalTime' in df.columns else 0
                }
                
            except Exception:
                continue
    
    return data

def create_performance_table(opt_level):
    """Crea tabella delle performance per OpenMP"""
    data = collect_omp_data(opt_level)
    data_seq = collect_seq_data(opt_level)

    if not data:
        return
    
    table_data = []
    
    for ram_mb in sorted(data.keys()):
        # Baseline sequenziale (1 thread)
        if 1 not in data[ram_mb]:
            continue

        baseline_time =  data_seq[ram_mb]['Sequential']['TotalTime']

        for num_threads in sorted(data[ram_mb].keys()):
            exec_time = data[ram_mb][num_threads]['ExecutionTime']
            creation_time = data[ram_mb][num_threads]['CreationTime']
            total_time = data[ram_mb][num_threads]['TotalTime']

            speedup = baseline_time / total_time if total_time > 0 else 0
            efficiency = speedup / num_threads if num_threads > 0 else 0
            
            table_data.append({
                'RAM Occupation (MB)': f'{ram_mb:.0f}',
                'Threads': num_threads,
                'Creation (s)': f'{creation_time:.4f}',
                'SA Build (s)': f'{exec_time:.4f}',
                'Total (s)': f'{total_time:.4f}',
                'Speedup': f'{speedup:.2f}',
                'Efficiency': f'{efficiency:.2%}'
            })
    
    if not table_data:
        return
    
    df = pd.DataFrame(table_data)
    
    # Crea figura per tabella
    fig, ax = plt.subplots(figsize=(14, len(table_data)*0.4 + 2))
    ax.axis('tight')
    ax.axis('off')
    
    # Crea tabella
    table = ax.table(cellText=df.values,
                    colLabels=df.columns,
                    cellLoc='center',
                    loc='center',
                    colWidths=[0.15, 0.08, 0.12, 0.12, 0.12, 0.10, 0.12])
    
    # Stile tabella
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Colora header
    for i in range(len(df.columns)):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Colora righe alternate
    for i in range(1, len(df) + 1):
        if i % 2 == 0:
            for j in range(len(df.columns)):
                table[(i, j)].set_facecolor('#f0f0f0')
        
    
    plt.title(f'OpenMP Performance Table - Optimization Level {opt_level}', 
             fontsize=14, fontweight='bold', pad=20)
    
    # Salva tabella
    output_dir = Path(tables_folder) / 'OMP_SA' / f'opt{opt_level}'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / 'performance_table.png'
    plt.savefig(output_file, bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"  Table saved: {output_file}")
    
    # Salva anche come CSV
    csv_file = output_dir / 'performance_data.csv'
    df.to_csv(csv_file, index=False)

def plot_speedup_by_threads(opt_level):
    """Plot speedup vs threads"""
    data = collect_omp_data(opt_level)
    data_seq = collect_seq_data(opt_level)

    if not data and not data_seq:
        return
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for idx, ram_mb in enumerate(sorted(data.keys())[:5]):
        if 1 not in data[ram_mb]:
            continue

        # calcoliamo speedup tenendo conto della versione sequenziale al numeratore
        baseline =  data_seq[ram_mb]['Sequential']['TotalTime']
        
        threads = sorted(data[ram_mb].keys())
        speedups = []
        
        for t in threads:
            speedup = baseline / data[ram_mb][t]['TotalTime']
            speedups.append(speedup)
        
        ax.plot(threads, speedups, 
               color=colors[idx % len(colors)],
               marker='o', markersize=8, linewidth=2,
               label=f'{ram_mb:.0f} MB')
    
    # Linea ideale
    max_threads = max(max(data[s].keys()) for s in data.keys())
    
    ax.set_xlabel('Number of Threads', fontsize=12)
    ax.set_ylabel('Speedup', fontsize=12)
    ax.set_title(f'OpenMP Speedup Analysis - opt{opt_level}', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', title='Occupation')
    ax.set_xlim(0.5, max_threads + 0.5)
    
    output_path = Path(plots_folder) / 'OMP_SA' / f'opt{opt_level}' / 'speedup_analysis.png'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    
    print(f"  Plot saved: {output_path}")

def main():
    print("="*60)
    print(" OpenMP Performance Analysis with Tables")
    print("="*60)
    
    for opt in range(4):
        print(f"\nProcessing opt{opt}...")
        create_performance_table(opt)
        plot_speedup_by_threads(opt)
    
    print("\n" + "="*60)
    print(" Analysis complete!")
    print("="*60)

if __name__ == "__main__":
    main()