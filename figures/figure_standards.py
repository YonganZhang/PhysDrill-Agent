"""Portable I/O and font compatibility for the supplied figure scripts."""
from pathlib import Path
import matplotlib as mpl
from matplotlib import font_manager
import pandas as pd

def read_packet(path):
    path = Path(path)
    return pd.read_csv(path if path.exists() else path.with_suffix('.csv.gz'))

def apply_sci_style():
    mpl.rcParams.update({'font.family':'serif',
        'font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],
        'pdf.fonttype':42, 'ps.fonttype':42, 'mathtext.fontset':'stix'})

def normalize_fonts(fig):
    family=font_manager.FontProperties(family=['serif']).get_name()
    for text in fig.findobj(mpl.text.Text):
        text.set_fontfamily(family)

def save_normalized(fig,path,dpi=300,also_pdf=True,allow_caption_text=True):
    options=dict(dpi=dpi,bbox_inches='tight',facecolor='white',pad_inches=.08)
    fig.savefig(path,**options)
    if also_pdf:
        fig.savefig(path.with_suffix('.pdf'),**options)
