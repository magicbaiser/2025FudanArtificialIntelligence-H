import matplotlib.pyplot as plt

epochs = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]

data = {
    'No Dropout': {
        'train_acc': [0.7866, 0.8619, 0.9059, 0.9368, 0.9615, 0.9771, 0.9873, 0.9918, 0.9937, 0.9941],
        'train_loss': [0.6120, 0.3950, 0.2684, 0.1837, 0.1147, 0.0745, 0.0458, 0.0326, 0.0275, 0.0262],
        'val_acc': [0.8030, 0.8452, 0.8591, 0.8720, 0.8894, 0.9017, 0.9082, 0.9112, 0.9122, 0.9126],
        'val_loss': [0.5740, 0.4597, 0.4375, 0.4076, 0.3794, 0.3360, 0.3237, 0.3163, 0.3178, 0.3181]
    },
    'Dropout 0.5': {
        'train_acc': [0.6899, 0.7725, 0.8163, 0.8442, 0.8678, 0.8835, 0.8974, 0.9066, 0.9125, 0.9172],
        'train_loss': [0.8923, 0.6504, 0.5217, 0.4502, 0.3746, 0.3327, 0.2897, 0.2614, 0.2486, 0.2393],
        'val_acc': [0.7432, 0.8222, 0.8433, 0.8631, 0.8762, 0.8915, 0.8945, 0.9030, 0.9041, 0.9066],
        'val_loss': [0.7486, 0.5170, 0.4779, 0.4033, 0.3700, 0.3315, 0.3296, 0.3030, 0.2977, 0.2910]
    },
    'Dropout 0.25': {
        'train_acc': [0.7205, 0.7971, 0.8374, 0.8629, 0.8838, 0.9025, 0.9133, 0.9237, 0.9300, 0.9292],
        'train_loss': [0.8018, 0.5832, 0.4665, 0.3894, 0.3301, 0.2810, 0.2453, 0.2187, 0.2030, 0.2001],
        'val_acc': [0.7712, 0.8230, 0.8539, 0.8765, 0.8762, 0.8942, 0.8986, 0.9063, 0.9062, 0.9084],
        'val_loss': [0.6645, 0.5190, 0.4320, 0.3739, 0.3773, 0.3246, 0.3156, 0.2930, 0.2883, 0.2843]
    }
}

styles = {
    'No Dropout': {'color': 'blue', 'linestyle': '-', 'marker': 'o'},
    'Dropout 0.5': {'color': 'red', 'linestyle': '-', 'marker': 'x'},  
    'Dropout 0.25': {'color': 'green', 'linestyle': '-', 'marker': '^'} 
}

fig_loss, axs_loss = plt.subplots(1, 2, figsize = (14, 6))
for method in data.keys():
    axs_loss[0].plot(epochs, data[method]['train_loss'], 
                     color = styles[method]['color'], linestyle = styles[method]['linestyle'], 
                     marker = styles[method]['marker'], label = f'{method}')
axs_loss[0].set_title('Training Loss', fontsize = 14, pad = 10)
axs_loss[0].set_xlabel('Epoch', fontsize = 12)
axs_loss[0].set_ylabel('Loss', fontsize = 12)
axs_loss[0].grid(True, linestyle = '--', alpha = 0.7)
axs_loss[0].legend(loc = 'best', fontsize = 10)
for method in data.keys():
    axs_loss[1].plot(epochs, data[method]['val_loss'], 
                     color = styles[method]['color'], linestyle = styles[method]['linestyle'], 
                     marker = styles[method]['marker'], label = f'{method}')
axs_loss[1].set_title('Validation Loss', fontsize = 14, pad = 10)
axs_loss[1].set_xlabel('Epoch', fontsize = 12)
axs_loss[1].set_ylabel('Loss', fontsize = 12)
axs_loss[1].grid(True, linestyle = '--', alpha = 0.7)
axs_loss[1].legend(loc = 'best', fontsize = 10)
plt.tight_layout()
plt.savefig('loss_vs_dropout_cifar10.png', dpi = 300, bbox_inches = 'tight')
print("Loss image saved as 'loss_vs_dropout_cifar10.png'")
plt.close(fig_loss)
fig_acc, axs_acc = plt.subplots(1, 2, figsize = (14, 6))
for method in data.keys():
    axs_acc[0].plot(epochs, data[method]['train_acc'], 
                    color = styles[method]['color'], linestyle = styles[method]['linestyle'], 
                    marker = styles[method]['marker'], label = f'{method}')
axs_acc[0].set_title('Training Accuracy', fontsize = 14, pad  =10)
axs_acc[0].set_xlabel('Epoch', fontsize = 12)
axs_acc[0].set_ylabel('Accuracy', fontsize = 12)
axs_acc[0].grid(True, linestyle = '--', alpha = 0.7)
axs_acc[0].legend(loc = 'best', fontsize = 10)
for method in data.keys():
    axs_acc[1].plot(epochs, data[method]['val_acc'], 
                    color = styles[method]['color'], linestyle = styles[method]['linestyle'], 
                    marker = styles[method]['marker'], label = f'{method}')
axs_acc[1].set_title('Validation Accuracy', fontsize = 14, pad = 10)
axs_acc[1].set_xlabel('Epoch', fontsize = 12)
axs_acc[1].set_ylabel('Accuracy', fontsize = 12)
axs_acc[1].grid(True, linestyle = '--', alpha = 0.7)
axs_acc[1].legend(loc = 'best', fontsize = 10)
plt.tight_layout()
plt.savefig('accuracy_vs_dropout_cifar10.png', dpi = 300, bbox_inches = 'tight')
print("Accuracy image saved as 'accuracy_vs_dropout_cifar10.png'")
plt.show()