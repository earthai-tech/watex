"""
====================================================
Fast AMT data processing from Stratagem hardware
====================================================

Short explanation about the process of AMT
data collected in a specific area with a Stratagem 
hardware.
"""

# License: BSD-3-Clause 
# Author: Kouadio Laurent 

#%
# * Context 
# This is a scheme for fast processing EDI data collected from 
# Stratagem hardware where data are not included the coordinates 
# in :term:`EDI` -files. The objective is to insert the coordinates 
# into the :term:`EDI` -file throught the :func:`~get_ll` then rewrite 
# the :term:`EDI` -file with :func:`~set_ll_and_export_edis`.
# New saved dta can be used to remove interferences noises, static shift effect 
# and dropped bad frequencies. 

#% Import required module. 
import copy 
import os 
from watex.utils import read_data 
from watex.methods import EM   
from watex.site import Profile, Location 
from watex.methods import MT   
from watex.utils import plot_tensors    
from watex.utils.plotutils import plot_strike  
from watex.utils.funcutils import rename_files 
#%%
# Set usefull functions for incorporating coordinates 
# into :term:`EDI` files. The coordinates were collected using 
# the Beijing projection. 

def get_ll ( data,  /, coordinate_system ='utm', epsg =15921, utm_zone ='49N'): 
    """ Get the coordinates """
    data = read_data(data, sanitize =True )
    p = Profile ( utm_zone = utm_zone, coordinate_system= coordinate_system, 
                 epsg = epsg ).fit(x='easting', y='northing', elev ='elev', 
                                   data = data )
    lat, lon = Location.to_latlon_in(p.y, p.x , utm_zone=utm_zone, 
                                    epsg =epsg, datum ='WGS84')
    return lon, lat , p.elev, data 
 
# Export new EDI-files 
def set_ll_and_export_edis ( 
        edipath, /, coord_file,   savepath , dataid =None, **kws) : 
    emo = EM().fit(edipath )
    # set longitude and latitude from Profile 
    lon, lat, elev, _ = get_ll (coord_file , **kws) 
    # read EM obj and reset attributes then rewrite object. 
    emo.longitude = lon 
    emo.latitude =lat 
    emo.elevation = elev 
    emo.rewrite (by ='id', dataid = dataid, savepath =savepath, edi_prefix=''  ) 
    return emo 
 
# * Update coordinates 
#%%
# Old coordinates wre reprocessed then transformed  to lon, lat which can be
# be saved to a new csv sheet. 
data_path = r'D:\project-Dafang\main'
#%%
lon, lat , _, data  = get_ll(os.path.join(data_path, 'all_coordinates.csv'))
data ['longitude'] = lon 
data ['latitude'] =lat 
data.to_csv (os.path.join(data_path, 'coordinates_end.csv'), index =False )

#%%
line='3'

basename=f'D{line}.'

EDIPATH =os.path.join(data_path, f'{line}')
edipath =os.path.join( EDIPATH, f'{line}HX')
coord_file=os.path.join( EDIPATH, f'{line}.csv' )
savepath =os.path.join( EDIPATH, f'{line}EDI') 
dst_path =os.path.join( EDIPATH, f'r{line}.EDI')

#%%
line='LINE1'

edipath = fr'D:\data\AMTinvEDI\AMTinvEDI\{line}'
savepath =fr'D:\data\AMTinvEDI\AMTinvEDI\{line}.EDI'
new_path =fr'D:\data\AMTinvEDI\AMTinvEDI\{line}.EDIP'
# set EMobj so use it to set rewrite the dataID # 
emo = EM().fit(edipath )

# export new EDI files .
# d1(OK) - D2 (reverse) D3(ok), D4(reverse), D5(ok)
# set_ll_and_export_edis ( 
#     emo.ediObjs_, 
#     coord_file=coord_file, 
#     savepath =savepath, 
#     # [::-1] is to used to reverse coordinates when the profile and the 
#     # the hardware numbering are opposite. 
#     dataid =['S{:02}'.format(ix) for ix in range ( len(emo.ediObjs_))]#[::-1]
#     )
#%
# * Process AMT data and export the results into new EDI files. 
freq_to_drop = [1e5, 7.94e+04,  6.31e+04,  5.01e+04, 2.51e+04, 1.58e+04, 1.00e+04,
                6.31e+03, 3.98e+03,  2.51e+03, 1.58e+03, 1.00e+03,
                6.31e+02, 3.98e+02, 1.58e+02, 1.00e+02,3.98e+02,
                5.01e+01, 3.98e+01,
            ] 
new_edipath =savepath 
#outpath =os.path.join( EDIPATH, f'{line}EDIP') # path to save new process EDI

em0 = EM().fit(new_edipath )
emc = copy.deepcopy(em0) # make a copy for safety
zc = MT(verbose =True ).fit( emc.ediObjs_ )
zc.remove_static_shift (nfreq="auto" , r = 1000,
                          ).remove_noises (method='base', # smooothed method .
    ).drop_frequencies (
        tol = None, freqs=freq_to_drop 
     ).out(savepath =savepath) 
#%
# * Visualization 
# Plot the raw resistivity and phases tensors at the first station.  
plot_tensors ( em0.ediObjs_, station =0 ) 

# * plot adjusted resistivity and phases at station 10.

plot_tensors (emc.ediObjs_, station = 10 )

# * Visualize the strike
#%

edipath =  new_path # new_edipath #
edi_fn_lst = [os.path.join(edipath,f) for f in os.listdir(edipath) 
        if f.endswith('.edi')] 
# plot_strike(edi_fn_lst ) 
# plot_strike(edi_fn_lst , kind = 1 ) # plot second type of plot.


# * Optionally, rename EDI  and save it.

src_path =new_path 

rename_files(src_path , dst_files= dst_path , basename =basename, trailer='')
#++++++++++++++++++++++

####################################################################################



import shutil
from pathlib import Path

def change_extension(
    source_dir: str,
    to: str,
    dest_path: str = None,
    extension: str = None
    ) -> None:
    """
    Change file extensions for a file or all files in a directory.

    Parameters
    ----------
    source_dir : str
        Path to a source file or directory containing files to process.
    to : str
        Target extension (with or without leading dot), e.g. 'csv' or '.csv'.
    dest_path : str, optional
        Destination directory to save renamed files. If None, files are
        renamed in-place (for a single file) or saved in the current
        working directory (for a directory). Non‑existent directories
        will be created automatically.
    extension : str, optional
        Filter for files to be processed: only files with this extension
        (with or without leading dot) will be changed. All files are
        processed if None.

    Raises
    ------
    FileNotFoundError
        If `source_dir` does not exist.
    """

    # Normalize the new extension and filter extension
    new_ext    = f".{to.lstrip('.')}"
    filter_ext = None if extension is None else f".{extension.lstrip('.')}"

    # Resolve and prepare destination directory
    if dest_path:
        dest = Path(dest_path).expanduser().resolve()
        dest.mkdir(parents=True, exist_ok=True)
    else:
        dest = Path.cwd()

    src = Path(source_dir).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Source not found: {source_dir}")

    # Gather files: single file or all files in directory
    if src.is_file():
        files = [src]
    else:  # assume directory
        files = [f for f in src.iterdir() if f.is_file()]

    for f in files:
        # Skip if filter doesn't match
        if filter_ext and f.suffix.lower() != filter_ext.lower():
            continue

        # Build new filename and target path
        new_name = f"{f.stem}{new_ext}"
        target   = dest / new_name

        # Try renaming; if that fails (e.g. across filesystems), copy + remove
        try:
            f.rename(target)
        except OSError:
            shutil.copy2(f, target)
            f.unlink()

























