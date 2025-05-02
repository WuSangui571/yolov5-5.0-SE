# import torch
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# print('Using device:', device)


# import torch
#
# print('CUDA available:', torch.cuda.is_available())
# if torch.cuda.is_available():
#     print('GPU count:', torch.cuda.device_count())
#     print('Current device index:', torch.cuda.current_device())
#     print('Device name:', torch.cuda.get_device_name(torch.cuda.current_device()))


import torch
print(torch.cuda.is_available())  # True
print(torch.cuda.current_device())  # 0
print(torch.cuda.get_device_name(0))  # NVIDIA GeForce GTX 1660 Ti

