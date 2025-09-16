#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Configurazione
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
informations_folder = 'Informations'
plots_folder = 'Plots'
tables_folder = 'Tables'

# Costante per conversione
BYTES_PER_CHAR = 32

def extract_size_bytes(csv_path):
    """Estrae dimensione dal nome file"""
    stem = Path(csv_path).stem
    try:
        return int(stem.split('_')[0])
    except:
        return None

def bytes_to_ram_mb(file_bytes):
    """Converte file size in RAM occupation (MB)"""
    ram_bytes = file_bytes * BYTES_PER_CHAR
    return ram_bytes / (1024 * 1024)

def collect_cuda_seq_data(opt_level):
    """Raccoglie dati CUDA e Sequential"""
    cuda_path = Path(informations_folder) / 'CUDA_SA' / 'ManberMyers_CUDA' / f'opt{opt_level}'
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
    
    # CUDA data
    if cuda_path.exists():
        for csv_file in sorted(cuda_path.glob('*.csv')):
            try:
                df = pd.read_csv(csv_file, delimiter=';')
                size = extract_size_bytes(csv_file)
                if size:
                    ram_mb = bytes_to_ram_mb(size)
                    if ram_mb not in data:
                        data[ram_mb] = {}
                    
                    cuda_threads = df['CUDAThreads'].iloc[0] if 'CUDAThreads' in df.columns else 512
                    
                    data[ram_mb]['CUDA'] = {
                        'ExecutionTime': df['ExecutionTime'].mean() if 'ExecutionTime' in df.columns else 0,
                        'CreationTime': df['CreationTime'].mean() if 'CreationTime' in df.columns else 0,
                        'TotalTime': df['TotalTime'].mean() if 'TotalTime' in df.columns else 0,
                        'Threads': cuda_threads
                    }
            except:
                continue
    
    return data

def create_cuda_performance_table(opt_level):
    """Crea tabella performance CUDA vs Sequential"""
    data = collect_cuda_seq_data(opt_level)
    if not data:
        return
    
    table_data = []
    
    for ram_mb in sorted(data.keys()):
        if 'Sequential' not in data[ram_mb] or 'CUDA' not in data[ram_mb]:
            continue
        
        seq_exec = data[ram_mb]['Sequential']['ExecutionTime']
        seq_creation = data[ram_mb]['Sequential']['CreationTime']
        seq_total = data[ram_mb]['Sequential']['TotalTime']
        
        cuda_exec = data[ram_mb]['CUDA']['ExecutionTime']
        cuda_creation = data[ram_mb]['CUDA']['CreationTime']
        cuda_total = data[ram_mb]['CUDA']['TotalTime']
        
        speedup = seq_total / cuda_total if cuda_total > 0 else 0
        
        table_data.append({
            'RAM Occupation (MB)': f'{ram_mb:.0f}',
            'Seq Creation (s)': f'{seq_creation:.4f}',
            'Seq SA Build (s)': f'{seq_exec:.4f}',
            'Seq Total (s)': f'{seq_total:.4f}',
            'CUDA Creation (s)': f'{cuda_creation:.4f}',
            'CUDA SA Build (s)': f'{cuda_exec:.4f}',
            'CUDA Total (s)': f'{cuda_total:.4f}',
            'Speedup': f'{speedup:.2f}x'
        })
    
    if not table_data:
        return
    
    df = pd.DataFrame(table_data)
    
    # Crea tabella grafica
    fig, ax = plt.subplots(figsize=(16, len(table_data)*0.5 + 2))
    ax.axis('tight')
    ax.axis('off')
    
    table = ax.table(cellText=df.values,
                    colLabels=df.columns,
                    cellLoc='center',
                    loc='center')
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.8)
    
    # Stile header
    for i in range(len(df.columns)):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Colora righe e speedup
    for i in range(1, len(df) + 1):
        if i % 2 == 0:
            for j in range(len(df.columns)):
                table[(i, j)].set_facecolor('#f0f0f0')
        
    
    plt.title(f'CUDA Performance Comparison - Optimization Level {opt_level}',
             fontsize=14, fontweight='bold', pad=20)
    
    # Salva
    output_dir = Path(tables_folder) / 'CUDA_SA' / f'opt{opt_level}'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / 'performance_table.png'
    plt.savefig(output_file, bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"  Table saved: {output_file}")
    
    # Salva CSV
    csv_file = output_dir / 'performance_data.csv'
    df.to_csv(csv_file, index=False)

def plot_cuda_speedup(opt_level):
    """Plot speedup CUDA vs Sequential"""
    data = collect_cuda_seq_data(opt_level)
    if not data:
        return
    
    ram_mbs = []
    speedups = []
    
    for ram_mb in sorted(data.keys()):
        if 'Sequential' in data[ram_mb] and 'CUDA' in data[ram_mb]:
            speedup = data[ram_mb]['Sequential']['TotalTime'] / data[ram_mb]['CUDA']['TotalTime']
            ram_mbs.append(ram_mb)
            speedups.append(speedup)
    
    if not speedups:
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(ram_mbs, speedups, 'ro-', linewidth=2, markersize=8, label='CUDA Speedup')
    ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.5, label='No speedup')
    
    # Annotazioni
    for x, y in zip(ram_mbs, speedups):
        ax.annotate(f'{y:.1f}x', xy=(x, y), xytext=(0, 10),
                   textcoords='offset points', ha='center', fontsize=9)
    
    ax.set_xlabel('RAM Occupation (MB)', fontsize=12)
    ax.set_ylabel('Speedup vs Sequential', fontsize=12)
    ax.set_title(f'CUDA Speedup Analysis - opt{opt_level}', fontsize=14, fontweight='bold')
    
    if len(ram_mbs) > 5:
        ax.set_xscale('log')
        ax.set_xlabel('RAM Occupation (MB, log scale)', fontsize=12)
    
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    output_path = Path(plots_folder) / 'CUDA_SA' / f'opt{opt_level}' / 'speedup_analysis.png'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    
    print(f"  Plot saved: {output_path}")

def main():
    print("="*60)
    print(" CUDA Performance Analysis with Tables")
    print("="*60)
    
    for opt in range(4):
        print(f"\nProcessing opt{opt}...")
        create_cuda_performance_table(opt)
        plot_cuda_speedup(opt)
    
    print("\n" + "="*60)
    print(" Analysis complete!")
    print("="*60)

if __name__ == "__main__":
    main()