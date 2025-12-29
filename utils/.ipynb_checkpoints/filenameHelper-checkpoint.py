
def update_filelist(old_list, new_list):
    version_prefix = '/'.join(new_list[0].split('/')[:-1])
    new_filename_set = set(map(lambda x: x.split('/')[-1], new_list))
    for i in range(len(old_list)):
        old_key = old_list[i].split('/')[-1]
        if old_key in new_filename_set:
            old_list[i] = f'{version_prefix}/{old_key}'
