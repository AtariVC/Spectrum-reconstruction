import copy

import numpy
import numpy as np
import os
import glob
from datetime import datetime

import matplotlib.pyplot as plt


def build_files_list(infolders: list, mask: str) -> list:
    # Iterate directory
    res = []
    try:
       # for n in infolders:
       #     # Iterate directory
       #     for file in os.listdir(n):
       #         #fuild full path
       #         fullname = os.path.join(n, file)
       #         #check sub folders
       #         isDir = os.path.isdir(fullname)
       #         if isDir:
       #             sub_folder_data = build_files_list([fullname], mask)
       #             if len(sub_folder_data) > 0:
       #                 res.append(sub_folder_data)
       #         elif file.endswith(mask):
       #             res.append(fullname)

        for n in infolders:
            dir_path = os.path.join(n, mask)
            for file in glob.glob(dir_path, recursive=True):
                res.append(file)

       # for path in infolders:
       #     # lookup recursive
       #     for dirpath, dirnames, files in os.walk(path):
       #
       #         if not files:
       #             continue
       #
       #         for name in files:
       #             print(os.path.join(dirpath, name))
       #             res.append(os.path.join(dirpath, name))

    except FileNotFoundError:
        print(f"The directory {infolders} does not exist")
    except PermissionError:
        print(f"Permission denied to access the directory {infolders}")
    except OSError as e:
        print(f"An OS error occurred: {e}")
    return res

def read_file_float_arr(file, sep = None, caption = False, date = None, dtype = None):
    #
    # Read a file fname and return an array of its values.
    # The file should contain floating point values arranged in a 1-
    # or 2-D array.
    #
    caption_ready = False

    # https://www.programiz.com/python-programming/datetime/strftime

    with open(file, "r") as datafile:
        fdata = datafile.readlines()  # Step 2: read in, line-by-line; X is a list

        n = len(fdata)
        y = []  # init output list: will append each row

        for i in range(n):  # Step 4: loop over all rows
            #check special characters to find comment lines
            if fdata[i].startswith(('%', '#', 'e', '//')):
                continue

            #ignore the first uncommented line as caption string
            if caption and (not caption_ready):
                caption_ready = True
                continue

            #ignore empty rows
            if len(fdata[i]) == 0:
                continue

            #regular data processing
            row = fdata[i].split(sep)  # Step 5: split the [i]th row at whitespace
            orow = []
            for j in range(len(row)):  # Step 6: overwrite each element with float ver
                #check day-time format
                #https://www.tutorialspoint.com/how-to-use-strptime-with-milliseconds-in-python
                if ':' in row[j]:
                    # Step 1: Parse the string without milliseconds
                    parsed_datetime = datetime.strptime(row[j][:-4], '%H:%M:%S')
                    # Step 2: Extract milliseconds separately and add them to the parsed datetime object
                    milliseconds = int(row[j][-3:])
                    parsed_datetime = parsed_datetime.replace(microsecond=milliseconds * 1000)

                    #https://docs-python.ru/standart-library/modul-datetime-python/primery-ispolzovanija-datetime-datetime/
                    #replace wrong/missed date
                    if date is not None:
                        dt = datetime.strptime(date, '%d.%m.%Y')
                        parsed_datetime = parsed_datetime.replace(year = dt.year)
                        parsed_datetime = parsed_datetime.replace(month = dt.month)
                        parsed_datetime = parsed_datetime.replace(day = dt.day)

                    #convert to seconds
                    orow.append(parsed_datetime.timestamp())

                elif (len(row[j])==1 and row[j]=='\n'):
                    continue
                elif (row[j].find('e-')>=0):
                    orow.append(-1)
                elif (row[j].find('proton')>=0):
                    orow.append(1)
                else:
                    cstr = row[j].replace(',', '.')
                    orow.append(float(cstr))
                # print("[{}]th row: {}".format(i, row))
            y.append(orow)

        # Final step could be to convert list to numpy array
        yarr = np.array(y, dtype=dtype)
        return yarr

def write_file_float_arr(out_filename, data, delm=" ", headerstr=''):
    try:
        #check file exist
        if not os.path.exists(out_filename):
            #data.tofile(out_filename, sep=delm, format='%e')
            np.savetxt(out_filename, data, delimiter = delm,  fmt='%e', header=headerstr, comments='')
            #with open(out_filename, 'w') as of:
            #    of.write(data)
        else:
            #remove file at first
            os.remove(out_filename)
            write_file_float_arr(out_filename, data, delm, headerstr)

    except RuntimeError:
        import traceback
        traceback.print_exc()


def reed_tiffdata(files, channels, th_channel = 1):
    #read 2byte TIFF files and extract data from selected channels
    img_profile = np.empty((0, len(channels)))
    for f in files:
        img = plt.imread(f)
        #imgplot = plt.imshow(img, cmap='gray')
        #plt.show()
        imgdata = img[:,channels]
        profile = np.sum(imgdata, axis=0).reshape(1,len(channels))
        img_profile = np.append(img_profile, profile, axis=0)

    #find row with maximal signal
    sorted_profile = img_profile[img_profile[:, th_channel].argsort()]
    #ind = np.argmax(img_profile[:,th_channel])
    extra = sorted_profile[-3:,:]
    out = np.mean(extra,axis=0)
    out_rms = np.std(extra,axis=0)
    return (out, out_rms)



