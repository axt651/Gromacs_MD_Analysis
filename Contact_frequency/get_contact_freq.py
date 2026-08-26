from natsort import natsorted

def get_contact_freq(_ls_contact,cutoff_contact_freq, bwtable):

    _all_hhcontacts = []
    for i in range(len(_ls_contact)):
        _all_hhcontacts = _all_hhcontacts + list(set(_ls_contact[i]))

    ls_resids = natsorted(list(set(_all_hhcontacts)))

    ls_resids2 = []
    ls_bw = []
    ls_contact = []
    for i_resids in ls_resids:
        contact_freq = round(_all_hhcontacts.count(i_resids)/len(_ls_contact),2)
        if ( contact_freq > cutoff_contact_freq):
            ls_resids2.append(i_resids)
            ls_contact.append(contact_freq)
            try:
                print(i_resids, bwtable[i_resids], contact_freq)
                ls_bw.append(bwtable[i_resids])
            except:
                print(i_resids, "Loop_"+str(i_resids), contact_freq)
                ls_bw.append("Loop_"+str(i_resids))

    return ls_resids2, ls_bw, ls_contact
