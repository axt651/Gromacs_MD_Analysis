import matplotlib.pyplot as plt
import numpy as np

def heatmap1D(labels, rawdata, title='', tick_max=1, tick_min=0, tick_gap=0.5):
    # datain
    ls_data = rawdata
    ls_labels = labels
    title_diff = title

    tick_label_size = 12

    # convert datain from list to np array
    np_data = np.array([ls_data])
    x = np.empty([5, np_data.shape[1]])
    x[:, :] = np_data

    plt.figure(figsize=(20, 20))
    plt.imshow(x, interpolation='nearest', cmap=plt.cm.YlOrRd, aspect=0.25)
#     plt.imshow(x, interpolation='nearest', cmap=plt.cm.bwr, aspect=0.25)
    cbar = plt.colorbar(orientation='vertical', shrink=0.15, pad=0.02, aspect=10,
                        ticks=(np.arange(tick_min, tick_max + tick_gap, tick_gap)))
    cbar.ax.tick_params('both', length=10, width=2, which='major', labelsize=tick_label_size)
    # l=max(np.hstack(x).min(), np.hstack(x).max(), key=abs)
    plt.clim(tick_min, tick_max)
    ax = plt.gca()

    ax.tick_params('both', length=2, width=0, which='major')
    ax.set_xticks(np.arange(0, len(ls_labels), 1))
    # ax.set_xticklabels(ls_labels, fontsize=14, rotation=90)
    ax.set_xticklabels(ls_labels, fontsize=14, rotation=45)
    ax.get_yaxis().set_visible(False)
    ax.set_ylim(0, 4)

    ax.set_xlabel('', fontsize=10)
    ax.set_title(title_diff, fontsize=25)

    grid = np.reshape(ls_data, (-1, len(ls_labels)))
    for (j, i), label in np.ndenumerate(grid):
        ax.text(i, j + 2.5, label, ha='center', va='top', fontsize=13)
        # ax.text(i,j,label,ha='center',va='center')
    for black_border_line in np.arange(0.5, 0.5 + len(ls_labels), 1):
        plt.axvline(x=black_border_line, color='black')

def heatmap1D_diff(pair_a_bw,pair_a_contact,pair_a_name,pair_b_bw,pair_b_contact,pair_b_name,
                   tick_max=1, tick_min=-1, tick_gap=0.5):

    ls_diff = []
    ls_diff_labels = []
    for i in range(len(pair_b_bw)):
        if (pair_a_bw[i] == pair_b_bw[i]):
            ls_diff_labels.append(pair_b_bw[i])
            ls_diff.append(round(pair_a_contact[i]-pair_b_contact[i],2))
        else:
            ls_diff_labels.append(pair_a_bw[i]+"-"+pair_b_bw[i])
            ls_diff.append(round(pair_a_contact[i]-pair_b_contact[i],2))

    # datain
    ls_data = ls_diff
    ls_labels = ls_diff_labels
    title_diff = pair_a_name+"-"+pair_b_name

    # tick
    #tick_max = 1
    #tick_min = -1
    #tick_gap = 0.5
    tick_label_size = 12

    # convert datain from list to np array
    np_data =np.array([ls_data])
    x = np.empty([5,np_data.shape[1]])
    x[:,:] = np_data

    plt.figure(figsize=(20,20))
    #plt.imshow(x, interpolation='nearest', cmap=plt.cm.RdBu, aspect=0.25)
    plt.imshow(x, interpolation='nearest', cmap=plt.cm.bwr, aspect=0.25)
    cbar = plt.colorbar(orientation='vertical', shrink=0.15, pad=0.02, aspect=10,
                        ticks = (np.arange(tick_min,tick_max+tick_gap,tick_gap)))
    cbar.ax.tick_params('both', length=10, width=2, which='major', labelsize=tick_label_size)
    # l=max(np.hstack(x).min(), np.hstack(x).max(), key=abs)
    plt.clim(tick_min,tick_max)
    ax=plt.gca()

    ax.tick_params('both', length=2, width=0, which='major')
    ax.set_xticks(np.arange(0,len(ls_labels),1))
    ax.set_xticklabels(ls_labels, fontsize=14, rotation=90)
    ax.get_yaxis().set_visible(False)
    ax.set_ylim(0,4)

    ax.set_xlabel('', fontsize = 10)
    ax.set_title(title_diff, fontsize = 25)

    grid = np.reshape(ls_data, (-1, len(ls_labels)))
    for (j,i),label in np.ndenumerate(grid):
        ax.text(i,j+2.5,label,ha='center',va='top', fontsize=13)
        #ax.text(i,j,label,ha='center',va='center')
    for black_border_line in np.arange(0.5, 0.5+len(ls_labels), 1):
        plt.axvline(x=black_border_line, color='black')
