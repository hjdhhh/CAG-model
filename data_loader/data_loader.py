import pickle
import torch
import numpy as np
import torch.utils.data as Data
import h5py
import scipy.io as scio
import numpy as np
from sympy.abc import alpha
import matplotlib.pyplot as plt
from collections import defaultdict

def Load_Dataset(dataset,
                 logger, data_path):
    if dataset == '2016.10a' or '2016.10c':
        classes = {'QAM16': 0, 'QAM64': 1, '8PSK': 2, 'WBFM': 3, 'BPSK': 4,
                   'CPFSK': 5, 'AM-DSB': 6, 'GFSK': 7, 'PAM4': 8, 'QPSK': 9, 'AM-SSB': 10}
    elif dataset == '2016.10b' or '2022.01a':
        classes = {'QAM16': 0, 'QAM64': 1, '8PSK': 2, 'WBFM': 3, 'BPSK': 4,
                   'CPFSK': 5, 'AM-DSB': 6, 'GFSK': 7, 'PAM4': 8, 'QPSK': 9}
    elif dataset == '2018.01a':
        classes = {b'00K': 0, b'4ASK': 1, b'8ASK': 2, b'BPSK': 3, b'QPSK': 4,
                   b'8PSK': 5, b'16PSK': 6, b'32PSK': 7, b'16APSK': 8, b'32APSK': 9,
                   b'64APSK': 10, b'128APSK': 11, b'16QAM': 12, b'32QAM': 13, b'64QAM': 14,
                   b'128QAM': 15, b'256QAM': 16, b'AM-SSB-WC': 17, b'AM-SSB-SC': 18,
                   b'AM-DSB-WC': 19, b'AM-DSB-SC': 20, b'FM': 21, b'GMSK': 22, b'OQPSK': 23}
    else:
        raise NotImplementedError(f'Not Implemented dataset:{dataset}')

    dataset_file = {'2016.10a': 'RML2016.10a_dict.pkl',
                    '2016.10b': 'RML2016.10b.dat',
                    '2016.10c': '2016.04C.multisnr.pkl',
                    '2018.01a': 'GOLD_XYZ_OSC.0001_1024.hdf5',
                    '2022.01a': 'RML22.pickle.01A',
                    }

    file_pointer = data_path + '/%s' % dataset_file.get(dataset)

    Signals = []
    Labels = []
    SNRs = []

    if dataset == '2016.10a' or dataset == '2016.10b' or dataset == '2016.10c' or dataset == '2022.01a':
        Set = pickle.load(open(file_pointer, 'rb'), encoding='latin1')
        snrs, mods = map(lambda j: sorted(list(set(map(lambda x: x[j], Set.keys())))), [1, 0])

        for mod in mods:
            for snr in snrs:
                Signals.append(Set[(mod, snr)])
                for i in range(Set[(mod, snr)].shape[0]):
                    Labels.append(mod)
                    SNRs.append(snr)

        Signals = np.vstack(Signals)
        Signals = torch.from_numpy(Signals.astype(np.float32))
        # Signals = Signals.permute(0, 1, 2)  # 变换数据1,2,128
        Signals = Signals.permute(0, 2, 1)  # 1,128,2

        Labels = [classes[i] for i in Labels]  # mapping modulation formats(str) to int
        Labels = np.array(Labels, dtype=np.int64)
        Labels = torch.from_numpy(Labels)

    else:
        f = h5py.File(file_pointer)
        Signals = f['X'][:]
        Labels = f['Y'][:]
        SNRs = f['Z'][:]
        f.close()

        Signals = torch.from_numpy(Signals.astype(np.float32))
        # Signals = Signals.permute(0, 2, 1)  # X:(2555904, 2, 1024)

        SNRs = SNRs.tolist()
        snrs = list(np.unique(SNRs))
        mods = list(classes.keys())

        Labels = np.argwhere(Labels == 1)[:, 1]
        Labels = np.array(Labels, dtype=np.int64)
        Labels = torch.from_numpy(Labels)

    logger.info('*' * 20)
    logger.info(f'Signals.shape: {list(Signals.shape)}')
    logger.info(f'Labels.shape: {list(Labels.shape)}')
    logger.info('*' * 20)

    return Signals, Labels, SNRs, snrs, mods

def Dataset_Split(Signals, Labels, snrs, SNRs, mods, logger, train_samples_per_class=800, test_samples_per_class=200):
    print(Signals.shape, Labels.shape, snrs, mods)

    valid_snrs = [snr for snr in snrs ]#if snr >= 0]

    indices_dict = defaultdict(list)

    for idx, (label, snr) in enumerate(zip(Labels.numpy(), SNRs)):
        mod = mods[label.item()]
        if snr in valid_snrs:
            indices_dict[(mod, snr)].append(idx)

    train_idx = []
    test_idx = []

    for (mod, snr), indices in indices_dict.items():
        if len(indices) < (train_samples_per_class + test_samples_per_class):
            raise ValueError(
                f"Insufficient samples for class {mod} at SNR {snr}. Need at least {train_samples_per_class + test_samples_per_class} but got {len(indices)}")

        # 随机选择训练样本
        np.random.shuffle(indices)
        train_indices = indices[:train_samples_per_class]
        test_indices = indices[train_samples_per_class:train_samples_per_class + test_samples_per_class]

        train_idx.extend(train_indices)
        test_idx.extend(test_indices)
    np.random.shuffle(train_idx)
    np.random.shuffle(test_idx)
    # 根据索引提取数据
    Signals_train = Signals[train_idx]
    Labels_train = Labels[train_idx]
    Signals_test = Signals[test_idx]
    Labels_test = Labels[test_idx]

    Signals_train1 = np.expand_dims(Signals_train, axis=1)
    Signals_test1 = np.expand_dims(Signals_test, axis=1)
    Signals_train2,Signals_test2 = to_fft_real_imag(Signals_train1,Signals_test1,128)
    Signals_train3,Signals_test3 = to_amp_phase(Signals_train1,Signals_test1,128)
    Signals_train,Signals_test = np.concatenate((Signals_train1,Signals_train2,Signals_train3),3),np.concatenate((Signals_test1,Signals_test2,Signals_test3),3)
    #Signals_train,Signals_test =np.transpose(Signals_train, (0, 3, 2, 1)),np.transpose(Signals_test, (0, 3, 2, 1))
    Signals_train, Signals_test = torch.Tensor(Signals_train), torch.Tensor(Signals_test)
    print(Signals_train.shape)
    print(Labels_train.shape)
    print(Signals_test.shape)
    print(Labels_test.shape)

    logger.info(f"Signal_train.shape: {list(Signals_train.shape)}")
    logger.info(f"Signal_test.shape: {list(Signals_test.shape)}")
    logger.info('*' * 20)
    return (Signals_train, Labels_train), (Signals_test, Labels_test), test_idx

def Create_Data_Loader(train_set, val_set, cfg, logger):
    train_data = Data.TensorDataset(*train_set)
    val_data = Data.TensorDataset(*val_set)

    train_loader = Data.DataLoader(
        dataset=train_data,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )

    val_loader = Data.DataLoader(
        dataset=val_data,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )

    logger.info(f"train_loader batch: {len(train_loader)}")
    logger.info(f"val_loader batch: {len(val_loader)}")

    return train_loader, val_loader

def to_amp_phase(X_train,X_test,nsamples):
    X_train_cmplx = X_train[:,:,:,0] + 1j* X_train[:,:,:,1]
    X_test_cmplx = X_test[:,:,:,0] + 1j* X_test[:,:,:,1]

    X_train_amp = np.abs(X_train_cmplx)
    X_test_amp = np.abs(X_test_cmplx)
    max_amp = np.max(X_train_amp,X_test_amp)
    X_train_amp /= max_amp
    X_test_amp /= max_amp
    #print(X_train_amp.shape)
    X_train_ang = np.arctan2(X_train[:,:,:,1],X_train[:,:,:,0])/np.pi
    X_test_ang = np.arctan2(X_test[:,:,:,1],X_test[:,:,:,0])/np.pi

    X_train_amp = np.expand_dims(X_train_amp,axis=3)
    X_test_amp = np.expand_dims(X_test_amp,axis=3)

    X_train_ang = np.expand_dims(X_train_ang,axis=3)
    X_test_ang = np.expand_dims(X_test_ang,axis=3)

    X_train = np.concatenate((X_train_amp,X_train_ang), axis=3)
    X_test = np.concatenate((X_test_amp,X_test_ang), axis=3)
    return (X_train,X_test)

def to_fft_real_imag(X_train, X_test, nsamples):
    X_train_cmplx = X_train[:,:,:,0] + 1j* X_train[:,:,:,1]
    X_test_cmplx = X_test[:,:,:,0] + 1j* X_test[:,:,:,1]

    X_train_cmplx = np.expand_dims(X_train_cmplx,axis=3)
    X_test_cmplx = np.expand_dims(X_test_cmplx,axis=3)

    X_train_fft = np.fft.fft(X_train_cmplx, axis=2)/np.sqrt(128)
    X_test_fft = np.fft.fft(X_test_cmplx, axis=2)/np.sqrt(128)

    #分离实部和虚部
    X_train_real = np.real(X_train_fft)
    X_train_imag = np.imag(X_train_fft)

    X_test_real = np.real(X_test_fft)
    X_test_imag = np.imag(X_test_fft)
    # 合并实部和虚部
    X_train = np.concatenate((X_train_real, X_train_imag), axis=3)
    X_test = np.concatenate((X_test_real, X_test_imag), axis=3)

    return (X_train, X_test)

