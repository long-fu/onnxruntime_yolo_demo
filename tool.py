# out = 80 * 80 + 40 * 40 + 20 * 20
# print(out * 3)
# index = 0
import numpy as np
rg_value = [[1,2],[3,4],[5,6],[7,8]]
arlist = np.array([[1,2],[3,4],[5,6],[7,8]])
# scores = pred[:, 4] # 表示第4列
print(arlist[:,1])

# temp_index = 0
# # for i in range(3):
# #     # print("i index", index)
# #     for j in range(3):
# #         temp_index += 1
# #         # print("j index", index)
# #         for k in range(rg_value[i]):
# #             for l in range(rg_value[i]):
# #                 index = index + 1
# # for k in range(rg_value[0]):
# #     for l in range(rg_value[0]):
# #         index = index + 1        
# for j in range(3):
#     temp_index += 1
#     # print("j index", index)
#     for k in range(rg_value[j]):
#         for l in range(rg_value[j]):
#             index = index + 1        
# print("index = ", index , " ", temp_index)                