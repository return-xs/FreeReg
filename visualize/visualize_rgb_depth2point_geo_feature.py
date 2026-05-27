import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'FreeReg'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'FCGF'))

from FreeReg.pipeline.gen_feat import pipeline_feat
from FCGF.util.visualization import get_colored_point_cloud_feature
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from PIL import Image
from omegaconf import OmegaConf

def gen_config(cfg_path):
    return OmegaConf.load(cfg_path)

if __name__ == "__main__":

    config_path = '/home/data/return/paper_exam/FreeReg/config/3dmatch.yaml'

    cfg = gen_config(config_path)

    print(f'config: {cfg.feat}')

    cfg.feat.cn.ckpts.basic = './FreeReg/' + cfg.feat.cn.ckpts.basic
    cfg.feat.fcgf.pth = './FreeReg/' + cfg.feat.fcgf.pth
    feat = pipeline_feat(cfg, 
                      update_df_feat=True,
                      update_gf_feat=True
                      )
    
    np.set_printoptions(suppress=True)  # 取消默认科学计数法，open3d无法读取科学计数法表示
    
    # 设置路径
    npy_path = '/home/data/return/paper_exam/FreeReg/data/3dmatch/7-scenes-redkitchen/eval/query/0.depth.gen.npy'
    rgb_path = '/home/data/return/paper_exam/FreeReg/data/3dmatch/7-scenes-redkitchen/query/0.color.png'
    
    # 加载深度数据
    depth_data = np.load(npy_path)
    zoe_spconv_f = feat.spconv_feature_extract(depth_data, 
                                                    dpt_scale=1,
                                                    intrinsic=cfg.meta.rgb_intrinsic, 
                                                    extrinsic=np.eye(4),
                                                    zoe=True) # {pc:,feat:}
    
    pc = zoe_spconv_f['pc']

    feat = zoe_spconv_f['feat']

    
    vis_pcd = o3d.geometry.PointCloud()
    vis_pcd.points = o3d.utility.Vector3dVector(pc)

    vis_pcd = get_colored_point_cloud_feature(vis_pcd,
                                                feat.detach().cpu().numpy(),
                                                voxel_size=0.025)
    # o3d.visualization.draw_geometries([vis_pcd])

    ## 保存截图
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False)
    vis.add_geometry(vis_pcd)
    
    # 更新渲染器
    vis.poll_events()
    vis.update_renderer()
    
    # 捕获图像
    image = vis.capture_screen_float_buffer(do_render=True)
    vis.destroy_window()
    
    # 转换并保存图像
    image_array = np.asarray(image) * 255
    image_pil = Image.fromarray(image_array.astype(np.uint8))
    image_pil.save("zoe_pointcloud.png")
    print("Point cloud visualization saved to zoe_pointcloud.png")
    



    