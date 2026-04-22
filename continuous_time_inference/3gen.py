import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import scipy.io
from scipy.interpolate import griddata
from mpl_toolkits.mplot3d import Axes3D
import time
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable
from pyDOE import lhs
from sklearn.model_selection import train_test_split

# 检查 GPU 是否可用
gpus = tf.config.experimental.list_physical_devices('GPU')
cpus = tf.config.experimental.list_physical_devices('CPU')
print(gpus, cpus)

# 配置 GPU 内存按需增长
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# 确保 GPU 可用
print("Using GPU")

np.random.seed(1234)
tf.random.set_seed(1234)

class PhysicsInformedNN_tur2(tf.keras.Model):
    def __init__(self, X_u, u, X_f, layer_size, lb, ub, nu):
        super(PhysicsInformedNN_tur2, self).__init__()
        self.lb = lb
        self.ub = ub
    
        self.x_u = X_u[:,1:4]
        self.t_u = X_u[:,0:1]
        self.x_f = X_f[:,1:4]
        self.t_f = X_f[:,0:1]
        self.u = u
        self.layer_size = layer_size
        self.nu = nu
        
        # Initialize NNs
        self.weight_s, self.biase_s = self.initialize_NN(layer_size)
        
        # 使用 tf.Variable 替代 placeholder
        self.x_u_tf = tf.Variable(self.x_u, dtype=tf.float32)
        self.t_u_tf = tf.Variable(self.t_u, dtype=tf.float32)
        self.u_tf = tf.Variable(self.u, dtype=tf.float32)
        self.x_f_tf = tf.Variable(self.x_f, dtype=tf.float32)
        self.t_f_tf = tf.Variable(self.t_f, dtype=tf.float32)
    
    def initialize_NN(self, layer_size):        
        weight_s = []
        biase_s = []
        num_layers = len(layer_size) 
        for l in range(0,num_layers-1):
            W = self.xavier_init(size=[layer_size[l], layer_size[l+1]])
            b = tf.Variable(tf.zeros([1,layer_size[l+1]], dtype=tf.float32), dtype=tf.float32)
            weight_s.append(W)
            biase_s.append(b)        
        return weight_s, biase_s
        
    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]        
        xavier_stddev = np.sqrt(2/(in_dim + out_dim))
        return tf.Variable(tf.random.normal([in_dim, out_dim], stddev=xavier_stddev), dtype=tf.float32)
    
    def neural_net(self, X, weight_s, biase_s):
        num_layers = len(weight_s) + 1
        #H = X  # 直接使用原始输入
        H = 2.0*(X - self.lb)/(self.ub - self.lb) - 1.0
        for l in range(0,num_layers-2):
            W = weight_s[l]
            b = biase_s[l]
            H = tf.tanh(tf.add(tf.matmul(H, W), b))
        W = weight_s[-1]
        b = biase_s[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y
            
    def net_u(self, x, t):
        u = self.neural_net(tf.concat([x, t], 1), self.weight_s, self.biase_s)
        return u
    
    def net_f(self, x, t, Input):
        # 确保Input是2D张量
        Input = tf.reshape(Input, [-1, 1]) if len(Input.shape) == 1 else Input
        
        with tf.GradientTape(persistent=True) as tape:
            tape.watch([x, t])
            u = self.net_u(x, t)
            u_t = tape.gradient(u, t)
            u_tt = tape.gradient(u_t, t)
        f = (0.18*u_tt + 0.9*u_t + u - x[:,0]*Input)*0.4  # governor+turbine
        return f, u
    
    def compute_loss(self, Input=None):
        u_pred = self.net_u(self.x_u_tf, self.t_u_tf) 
        #f_pred, u_pred_2 = self.net_f(self.x_f_tf, self.t_f_tf, Input)
        
        loss_u = tf.reduce_mean(tf.square(self.u_tf - u_pred))

        # 分批计算物理损失
        num_points = tf.shape(self.x_f_tf)[0]
        batch_size=6000
        num_batches = tf.cast(tf.math.ceil(num_points / batch_size), tf.int32)
        
        total_loss_f = 0.0
        for i in range(num_batches):
            start = i * batch_size
            end = tf.minimum(start + batch_size, num_points)
            
            # 获取当前批次的x_f, t_f和Input
            x_f_batch = tf.gather(self.x_f_tf, tf.range(start, end))
            t_f_batch = tf.gather(self.t_f_tf, tf.range(start, end))
            input_batch = tf.gather(Input, tf.range(start, end)) if Input is not None else None
            
            # 计算当前批次的物理损失
            f_pred, _ = self.net_f(x_f_batch, t_f_batch, input_batch)
            batch_loss_f = tf.reduce_mean(tf.square(f_pred))
            total_loss_f += batch_loss_f * tf.cast(end - start, tf.float32)

         # 计算平均物理损失
        loss_f = total_loss_f / tf.cast(num_points, tf.float32)

        #loss_f = tf.reduce_mean(tf.square(f_pred))
        total_loss = loss_u + loss_f
        
        return total_loss
    
    def get_trainable_variables(self):
        return self.weight_s + self.biase_s
    
    def predict(self, X_star):
        X_star_tf = tf.Variable(X_star, dtype=tf.float32)
        
        u_star = self.net_u(X_star_tf[:,1:4], X_star_tf[:,0:1])
               
        return u_star.numpy()
    
class PhysicsInformedNN_tur3(tf.keras.Model):
    def __init__(self, X_u, u, X_f, layer_size, lb, ub, nu):
        super(PhysicsInformedNN_tur3, self).__init__()
        self.lb = lb
        self.ub = ub
    
        self.x_u = X_u[:,1:4]
        self.t_u = X_u[:,0:1]
        self.x_f = X_f[:,1:4]
        self.t_f = X_f[:,0:1]
        self.u = u
        self.layer_size = layer_size
        self.nu = nu
        
        # Initialize NNs
        self.weight_s, self.biase_s = self.initialize_NN(layer_size)
        
        # 使用 tf.Variable 替代 placeholder
        self.x_u_tf = tf.Variable(self.x_u, dtype=tf.float32)
        self.t_u_tf = tf.Variable(self.t_u, dtype=tf.float32)
        self.u_tf = tf.Variable(self.u, dtype=tf.float32)
        self.x_f_tf = tf.Variable(self.x_f, dtype=tf.float32)
        self.t_f_tf = tf.Variable(self.t_f, dtype=tf.float32)
    
    def initialize_NN(self, layer_size):        
        weight_s = []
        biase_s = []
        num_layers = len(layer_size) 
        for l in range(0,num_layers-1):
            W = self.xavier_init(size=[layer_size[l], layer_size[l+1]])
            b = tf.Variable(tf.zeros([1,layer_size[l+1]], dtype=tf.float32), dtype=tf.float32)
            weight_s.append(W)
            biase_s.append(b)        
        return weight_s, biase_s
        
    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]        
        xavier_stddev = np.sqrt(2/(in_dim + out_dim))
        return tf.Variable(tf.random.normal([in_dim, out_dim], stddev=xavier_stddev), dtype=tf.float32)
    
    def neural_net(self, X, weight_s, biase_s):
        num_layers = len(weight_s) + 1
        #H = X  # 直接使用原始输入
        H = 2.0*(X - self.lb)/(self.ub - self.lb) - 1.0
        for l in range(0,num_layers-2):
            W = weight_s[l]
            b = biase_s[l]
            H = tf.tanh(tf.add(tf.matmul(H, W), b))
        W = weight_s[-1]
        b = biase_s[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y
            
    def net_u(self, x, t):
        u = self.neural_net(tf.concat([x, t], 1), self.weight_s, self.biase_s)
        return u
    
    def net_f(self, x, t, Input):
        # 确保Input是2D张量
        Input = tf.reshape(Input, [-1, 1]) if len(Input.shape) == 1 else Input
        
        with tf.GradientTape(persistent=True) as tape:
            tape.watch([x, t])
            u = self.net_u(x, t)
            u_t = tape.gradient(u, t)
            u_tt = tape.gradient(u_t, t)
        f = (0.18*u_tt + 0.9*u_t + u - x[:,1]*Input)*0.4  # governor+turbine
        return f, u
    
    def compute_loss(self, Input=None):
        u_pred = self.net_u(self.x_u_tf, self.t_u_tf) 
        #f_pred, u_pred_2 = self.net_f(self.x_f_tf, self.t_f_tf, Input)
        
        loss_u = tf.reduce_mean(tf.square(self.u_tf - u_pred))

        # 分批计算物理损失
        num_points = tf.shape(self.x_f_tf)[0]
        batch_size=6000
        num_batches = tf.cast(tf.math.ceil(num_points / batch_size), tf.int32)
        
        total_loss_f = 0.0
        for i in range(num_batches):
            start = i * batch_size
            end = tf.minimum(start + batch_size, num_points)
            
            # 获取当前批次的x_f, t_f和Input
            x_f_batch = tf.gather(self.x_f_tf, tf.range(start, end))
            t_f_batch = tf.gather(self.t_f_tf, tf.range(start, end))
            input_batch = tf.gather(Input, tf.range(start, end)) if Input is not None else None
            
            # 计算当前批次的物理损失
            f_pred, _ = self.net_f(x_f_batch, t_f_batch, input_batch)
            batch_loss_f = tf.reduce_mean(tf.square(f_pred))
            total_loss_f += batch_loss_f * tf.cast(end - start, tf.float32)

         # 计算平均物理损失
        loss_f = total_loss_f / tf.cast(num_points, tf.float32)

        #loss_f = tf.reduce_mean(tf.square(f_pred))
        total_loss = loss_u + loss_f
        
        return total_loss
    
    def get_trainable_variables(self):
        return self.weight_s + self.biase_s
    
    def predict(self, X_star):
        X_star_tf = tf.Variable(X_star, dtype=tf.float32)
        
        u_star = self.net_u(X_star_tf[:,1:4], X_star_tf[:,0:1])
               
        return u_star.numpy()
    
class PhysicsInformedNN_tur4(tf.keras.Model):
    def __init__(self, X_u, u, X_f, layer_size, lb, ub, nu):
        super(PhysicsInformedNN_tur4, self).__init__()
        self.lb = lb
        self.ub = ub
    
        self.x_u = X_u[:,1:4]
        self.t_u = X_u[:,0:1]
        self.x_f = X_f[:,1:4]
        self.t_f = X_f[:,0:1]
        self.u = u
        self.layer_size = layer_size
        self.nu = nu
        
        # Initialize NNs
        self.weight_s, self.biase_s = self.initialize_NN(layer_size)
        
        # 使用 tf.Variable 替代 placeholder
        self.x_u_tf = tf.Variable(self.x_u, dtype=tf.float32)
        self.t_u_tf = tf.Variable(self.t_u, dtype=tf.float32)
        self.u_tf = tf.Variable(self.u, dtype=tf.float32)
        self.x_f_tf = tf.Variable(self.x_f, dtype=tf.float32)
        self.t_f_tf = tf.Variable(self.t_f, dtype=tf.float32)
    
    def initialize_NN(self, layer_size):        
        weight_s = []
        biase_s = []
        num_layers = len(layer_size) 
        for l in range(0,num_layers-1):
            W = self.xavier_init(size=[layer_size[l], layer_size[l+1]])
            b = tf.Variable(tf.zeros([1,layer_size[l+1]], dtype=tf.float32), dtype=tf.float32)
            weight_s.append(W)
            biase_s.append(b)        
        return weight_s, biase_s
        
    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]        
        xavier_stddev = np.sqrt(2/(in_dim + out_dim))
        return tf.Variable(tf.random.normal([in_dim, out_dim], stddev=xavier_stddev), dtype=tf.float32)
    
    def neural_net(self, X, weight_s, biase_s):
        num_layers = len(weight_s) + 1
        #H = X  # 直接使用原始输入
        H = 2.0*(X - self.lb)/(self.ub - self.lb) - 1.0
        for l in range(0,num_layers-2):
            W = weight_s[l]
            b = biase_s[l]
            H = tf.tanh(tf.add(tf.matmul(H, W), b))
        W = weight_s[-1]
        b = biase_s[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y
            
    def net_u(self, x, t):
        u = self.neural_net(tf.concat([x, t], 1), self.weight_s, self.biase_s)
        return u
    
    def net_f(self, x, t, Input):
        # 确保Input是2D张量
        Input = tf.reshape(Input, [-1, 1]) if len(Input.shape) == 1 else Input
        
        with tf.GradientTape(persistent=True) as tape:
            tape.watch([x, t])
            u = self.net_u(x, t)
            u_t = tape.gradient(u, t)
            u_tt = tape.gradient(u_t, t)
        f = (0.18*u_tt + 0.9*u_t + u - x[:,2]*Input)*0.4  # governor+turbine
        return f, u
    
    def compute_loss(self, Input=None):
        u_pred = self.net_u(self.x_u_tf, self.t_u_tf) 
        #f_pred, u_pred_2 = self.net_f(self.x_f_tf, self.t_f_tf, Input)
        
        loss_u = tf.reduce_mean(tf.square(self.u_tf - u_pred))

        # 分批计算物理损失
        num_points = tf.shape(self.x_f_tf)[0]
        batch_size=6000
        num_batches = tf.cast(tf.math.ceil(num_points / batch_size), tf.int32)
        
        total_loss_f = 0.0
        for i in range(num_batches):
            start = i * batch_size
            end = tf.minimum(start + batch_size, num_points)
            
            # 获取当前批次的x_f, t_f和Input
            x_f_batch = tf.gather(self.x_f_tf, tf.range(start, end))
            t_f_batch = tf.gather(self.t_f_tf, tf.range(start, end))
            input_batch = tf.gather(Input, tf.range(start, end)) if Input is not None else None
            
            # 计算当前批次的物理损失
            f_pred, _ = self.net_f(x_f_batch, t_f_batch, input_batch)
            batch_loss_f = tf.reduce_mean(tf.square(f_pred))
            total_loss_f += batch_loss_f * tf.cast(end - start, tf.float32)

         # 计算平均物理损失
        loss_f = total_loss_f / tf.cast(num_points, tf.float32)

        #loss_f = tf.reduce_mean(tf.square(f_pred))
        total_loss = loss_u + loss_f
        
        return total_loss
    
    def get_trainable_variables(self):
        return self.weight_s + self.biase_s
    
    def predict(self, X_star):
        X_star_tf = tf.Variable(X_star, dtype=tf.float32)
        
        u_star = self.net_u(X_star_tf[:,1:4], X_star_tf[:,0:1])
               
        return u_star.numpy()
    
class PhysicsInformedNN_gen2(tf.keras.Model):
    def __init__(self, X_u, u, X_f, layer_size, lb, ub, nu):
        super(PhysicsInformedNN_gen2, self).__init__()
        self.lb = lb
        self.ub = ub
    
        self.x_u = X_u[:,1:4]
        self.t_u = X_u[:,0:1]
        self.x_f = X_f[:,1:4]
        self.t_f = X_f[:,0:1]
        self.u = u
        self.layer_size = layer_size
        self.nu = nu
        
        # Initialize NNs
        self.weight_s, self.biase_s = self.initialize_NN(layer_size)
        
        # 使用 tf.Variable 替代 placeholder
        self.x_u_tf = tf.Variable(self.x_u, dtype=tf.float32)
        self.t_u_tf = tf.Variable(self.t_u, dtype=tf.float32)
        self.u_tf = tf.Variable(self.u, dtype=tf.float32)
        self.x_f_tf = tf.Variable(self.x_f, dtype=tf.float32)
        self.t_f_tf = tf.Variable(self.t_f, dtype=tf.float32)
    
    def initialize_NN(self, layer_size):        
        weight_s = []
        biase_s = []
        num_layers = len(layer_size) 
        for l in range(0,num_layers-1):
            W = self.xavier_init(size=[layer_size[l], layer_size[l+1]])
            b = tf.Variable(tf.zeros([1,layer_size[l+1]], dtype=tf.float32), dtype=tf.float32)
            weight_s.append(W)
            biase_s.append(b)        
        return weight_s, biase_s
        
    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]        
        xavier_stddev = np.sqrt(2/(in_dim + out_dim))
        return tf.Variable(tf.random.normal([in_dim, out_dim], stddev=xavier_stddev), dtype=tf.float32)
    
    def neural_net(self, X, weight_s, biase_s):
        num_layers = len(weight_s) + 1
        #H = X  # 直接使用原始输入
        H = 2.0*(X - self.lb)/(self.ub - self.lb) - 1.0
        for l in range(0,num_layers-2):
            W = weight_s[l]
            b = biase_s[l]
            H = tf.tanh(tf.add(tf.matmul(H, W), b))
        W = weight_s[-1]
        b = biase_s[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y
            
    def net_u(self, x, t):
        u = self.neural_net(tf.concat([x, t], 1), self.weight_s, self.biase_s)
        return u
    
    def net_f(self, x, t, Input):
        # # 确保Input是2D张量
        # Input = tf.reshape(Input, [-1, 1]) if len(Input.shape) == 1 else Input
        
        with tf.GradientTape(persistent=True) as tape:
            tape.watch([x, t])
            u = self.net_u(x, t)
            u_t = tape.gradient(u, t)
            u_tt = tape.gradient(u_t, t)
        f = 10*u_t + 0.8*u + 0.2 - Input  #generator
        return f, u
    
    def compute_loss(self, Input=None):
        u_pred = self.net_u(self.x_u_tf, self.t_u_tf) 
        #f_pred, u_pred_2 = self.net_f(self.x_f_tf, self.t_f_tf, Input)
        
        loss_u = tf.reduce_mean(tf.square(self.u_tf - u_pred))
        
        # 分批计算物理损失
        num_points = tf.shape(self.x_f_tf)[0]
        batch_size=6000
        num_batches = tf.cast(tf.math.ceil(num_points / batch_size), tf.int32)
        
        total_loss_f = 0.0
        for i in range(num_batches):
            start = i * batch_size
            end = tf.minimum(start + batch_size, num_points)
            
            # 获取当前批次的x_f, t_f和Input
            x_f_batch = tf.gather(self.x_f_tf, tf.range(start, end))
            t_f_batch = tf.gather(self.t_f_tf, tf.range(start, end))
            input_batch = tf.gather(Input, tf.range(start, end)) if Input is not None else None
            
            # 计算当前批次的物理损失
            f_pred, _ = self.net_f(x_f_batch, t_f_batch, input_batch)
            batch_loss_f = tf.reduce_mean(tf.square(f_pred))
            total_loss_f += batch_loss_f * tf.cast(end - start, tf.float32)

         # 计算平均物理损失
        loss_f = total_loss_f / tf.cast(num_points, tf.float32)
        #loss_f = tf.reduce_mean(tf.square(f_pred))
        
        total_loss = loss_u + loss_f
        
        return total_loss
    
    def get_trainable_variables(self):
        return self.weight_s + self.biase_s
    
    def predict(self, X_star):
        X_star_tf = tf.Variable(X_star, dtype=tf.float32)
        
        u_star = self.net_u(X_star_tf[:,1:3], X_star_tf[:,0:1])
               
        return u_star.numpy()

def train_model(model1, model2, model3, model4, epochs=50000, Input=None):
    for epoch in range(epochs):
        # #根据epoch数调整学习率
        # if epoch < 50000:
        #     optimizer.learning_rate = 0.001
        # else:
        #     optimizer.learning_rate = 0.0005

        with tf.GradientTape() as tape:
    
            # 计算发电机模型的预测
            u_pred_gen = model1.net_u(model1.x_f_tf, model1.t_f_tf)
            # 计算涡轮模型的预测
            u_pred_tur = model2.net_u(model2.x_f_tf, model2.t_f_tf)
            u_pred_tur2 = model3.net_u(model3.x_f_tf, model3.t_f_tf)
            u_pred_tur3 = model4.net_u(model4.x_f_tf, model4.t_f_tf)
            
            loss1 = model1.compute_loss(u_pred_tur+u_pred_tur2+u_pred_tur3)
            loss2 = model2.compute_loss(u_pred_gen) 
            loss3 = model3.compute_loss(u_pred_gen) 
            loss4 = model4.compute_loss(u_pred_gen)
            loss=10*loss1+loss2+loss3+loss4
            

            # 获取所有可训练变量
            trainable_vars = (model1.get_trainable_variables() + 
                              model2.get_trainable_variables() + 
                              model3.get_trainable_variables() +
                              model4.get_trainable_variables())
            #trainable_vars = (model1.get_trainable_variables())
            gradients = tape.gradient(loss, trainable_vars)
            optimizer.apply_gradients(zip(gradients, trainable_vars))
            
            if epoch % 4000 == 0:
                print(f'Epoch {epoch}, Loss: {loss.numpy()}, loss1= {loss1}, loss2= {loss2}, loss3= {loss3}, loss4= {loss4}')
    # 保存模型权重
    model1.save_weights("Physics-Informed-Neural-Networks-for-Power-Systems-master/model/model1_3gen")
    model2.save_weights("Physics-Informed-Neural-Networks-for-Power-Systems-master/model/model2_3gen")
    model3.save_weights("Physics-Informed-Neural-Networks-for-Power-Systems-master/model/model3_3gen")
    model4.save_weights("Physics-Informed-Neural-Networks-for-Power-Systems-master/model/model4_3gen")

nu = 0.2
noise = 0.0        
N_u = 6200
N_f = 30000
layer_size = [4, 10, 10, 10, 10, 1]

data = scipy.io.loadmat('Physics-Informed-Neural-Networks-for-Power-Systems-master/Data/3gen.mat')
t = data['time'].flatten()[:, None]       # (Nt,1)
gain1 = data['gain1_values'].flatten()[:, None]      # (NR,1) 原R
gain2 = data['gain2_values'].flatten()[:, None] # (NR',1) 新增R'
gain3 = data['gain3_values'].flatten()[:, None]
Exact = np.real(data['omega_matrix'])        # 形状变为 (Nt, NR, NR')
Exact2 = np.real(data['p1_matrix']) 
Exact3 = np.real(data['p2_matrix']) 
Exact4 = np.real(data['p3_matrix'])

# 生成三维网格
T, X, Y, Z = np.meshgrid(t, gain1, gain2, gain3, indexing='ij')  # 形状均为 (Nt, NR, NR')
X_star = np.hstack((T.flatten()[:, None], 
                    X.flatten()[:, None], 
                    Y.flatten()[:, None],
                    Z.flatten()[:, None]))  # (Nt*NR*NR', 3)
u_star = Exact.flatten()[:, None]           # (Nt*NR*NR', 1)
u_star2 = Exact2.flatten()[:, None] 
u_star3 = Exact3.flatten()[:, None] 
u_star4 = Exact4.flatten()[:, None] 

# Domain bounds (now for 3D: x, x2, t)
lb = np.array([-29, -29, -29, 0.0])  # Updated for 3D
ub = np.array([-15, -15, -15, 10.0])     # Updated for 3D

# t=0 时的所有(R, R')组合
xx1 = np.hstack((T[0:1, :, :, :].reshape(-1, 1), 
                 X[0:1, :, :, :].reshape(-1, 1), 
                 Y[0:1, :, :, :].reshape(-1, 1),
                 Z[0:1, :, :, :].reshape(-1, 1)))  # (NR*NR', 3)
uu1_1 = Exact[0:1, :, :, :].reshape(-1, 1)           # (NR*NR', 1)
uu1_2 = Exact2[0:1, :, :, :].reshape(-1, 1)  
uu1_3 = Exact3[0:1, :, :, :].reshape(-1, 1) 
uu1_4 = Exact4[0:1, :, :, :].reshape(-1, 1) 

# R的最小值（R=-64.5）的所有(t, R')组合
xx2 = np.hstack((T[:, 0:1, :, :].reshape(-1, 1), 
                 X[:, 0:1, :, :].reshape(-1, 1), 
                 Y[:, 0:1, :, :].reshape(-1, 1),
                 Z[:, 0:1, :, :].reshape(-1, 1)))  # (Nt*NR', 3)
uu2_1 = Exact[:, 0:1, :, :].reshape(-1, 1)           # (Nt*NR', 1)
uu2_2 = Exact2[:, 0:1, :, :].reshape(-1, 1)  
uu2_3 = Exact3[:, 0:1, :, :].reshape(-1, 1) 
uu2_4 = Exact4[:, 0:1, :, :].reshape(-1, 1) 

# R的最大值（R=-15）的所有(t, R')组合
xx3 = np.hstack((T[:, -1:, :, :].reshape(-1, 1), 
                 X[:, -1:, :, :].reshape(-1, 1), 
                 Y[:, -1:, :, :].reshape(-1, 1),
                 Z[:, -1:, :, :].reshape(-1, 1)))  # (Nt*NR', 3)
uu3_1 = Exact[:, -1:, :, :].reshape(-1, 1)           # (Nt*NR', 1)
uu3_2 = Exact2[:, -1:, :, :].reshape(-1, 1)
uu3_3 = Exact3[:, -1:, :, :].reshape(-1, 1)
uu3_4 = Exact4[:, -1:, :, :].reshape(-1, 1)

# R'的最小值（如R'=a）的所有(t, R)组合
xx4 = np.hstack((T[:, :, 0:1, :].reshape(-1, 1), 
                 X[:, :, 0:1, :].reshape(-1, 1), 
                 Y[:, :, 0:1, :].reshape(-1, 1),
                 Z[:, :, 0:1, :].reshape(-1, 1)))  # (Nt*NR, 3)
uu4_1 = Exact[:, :, 0:1, :].reshape(-1, 1)           # (Nt*NR, 1)
uu4_2 = Exact2[:, :, 0:1, :].reshape(-1, 1)    
uu4_3 = Exact3[:, :, 0:1, :].reshape(-1, 1)    
uu4_4 = Exact4[:, :, 0:1, :].reshape(-1, 1) 

# R'的最大值（如R'=b）的所有(t, R)组合
xx5 = np.hstack((T[:, :, -1:, :].reshape(-1, 1), 
                 X[:, :, -1:, :].reshape(-1, 1), 
                 Y[:, :, -1:, :].reshape(-1, 1),
                 Z[:, :, -1:, :].reshape(-1, 1)))  # (Nt*NR, 3)
uu5_1 = Exact[:, :, -1:, :].reshape(-1, 1)           # (Nt*NR, 1)
uu5_2 = Exact2[:, :, -1:, :].reshape(-1, 1)
uu5_3 = Exact3[:, :, -1:, :].reshape(-1, 1)
uu5_4 = Exact4[:, :, -1:, :].reshape(-1, 1)

xx6 = np.hstack((T[:, :, :, 0:1].reshape(-1, 1), 
                 X[:, :, :, 0:1].reshape(-1, 1), 
                 Y[:, :, :, 0:1].reshape(-1, 1),
                 Z[:, :, :, 0:1].reshape(-1, 1)))
uu6_1 = Exact[:, :, :, 0:1].reshape(-1, 1)          
uu6_2 = Exact2[:, :, :, 0:1].reshape(-1, 1)
uu6_3 = Exact3[:, :, :, 0:1].reshape(-1, 1)
uu6_4 = Exact4[:, :, :, 0:1].reshape(-1, 1)

xx7 = np.hstack((T[:, :, :, -1:].reshape(-1, 1), 
                 X[:, :, :, -1:].reshape(-1, 1), 
                 Y[:, :, :, -1:].reshape(-1, 1),
                 Z[:, :, :, -1:].reshape(-1, 1)))
uu7_1 = Exact[:, :, :, -1:].reshape(-1, 1)          
uu7_2 = Exact2[:, :, :, -1:].reshape(-1, 1)
uu7_3 = Exact3[:, :, :, -1:].reshape(-1, 1)
uu7_4 = Exact4[:, :, :, -1:].reshape(-1, 1)

X_u_train = np.vstack([xx1, xx2, xx3, xx4, xx5, xx6, xx7])  # 所有边界点 (N_boundary, 3)
X_f_train = X_star
u_train = np.vstack([uu1_1, uu2_1, uu3_1, uu4_1, uu5_1, uu6_1, uu7_1])    # 对应目标值 (N_boundary, 1)
u_train2 = np.vstack([uu1_2, uu2_2, uu3_2, uu4_2, uu5_2, uu6_2, uu7_2]) 
u_train3 = np.vstack([uu1_3, uu2_3, uu3_3, uu4_3, uu5_3, uu6_3, uu7_3]) 
u_train4 = np.vstack([uu1_4, uu2_4, uu3_4, uu4_4, uu5_4, uu6_4, uu7_4]) 

# 随机采样（可选）
idx = np.random.choice(X_u_train.shape[0], N_u, replace=False)
X_u_train = X_u_train[idx, :]
u_train = u_train[idx, :]
u_train2 = u_train2[idx, :]
u_train3 = u_train3[idx, :]
u_train4 = u_train4[idx, :]

idx2 = np.random.choice(X_f_train.shape[0], N_f, replace=False)
X_f_train = X_f_train[idx2, :]

# 创建模型实例（两个模型）
model1 = PhysicsInformedNN_gen2(X_u_train, u_train, X_f_train, layer_size, lb, ub, nu)
model2 = PhysicsInformedNN_tur2(X_u_train, u_train2, X_f_train, layer_size, lb, ub, nu)
model3 = PhysicsInformedNN_tur3(X_u_train, u_train3, X_f_train, layer_size, lb, ub, nu)
model4 = PhysicsInformedNN_tur4(X_u_train, u_train4, X_f_train, layer_size, lb, ub, nu)

model1.load_weights("Physics-Informed-Neural-Networks-for-Power-Systems-master/model/model1_3gen")
model2.load_weights("Physics-Informed-Neural-Networks-for-Power-Systems-master/model/model2_3gen")
model3.load_weights("Physics-Informed-Neural-Networks-for-Power-Systems-master/model/model3_3gen")
model4.load_weights("Physics-Informed-Neural-Networks-for-Power-Systems-master/model/model4_3gen")

# # 创建优化器
optimizer = tf.optimizers.Adam(learning_rate=0.001)

# # 执行训练
final_pred = train_model(model1, model2, model3, model4, epochs=50000)