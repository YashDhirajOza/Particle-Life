import  cv2
import  numpy as np
import  math
from jax import jit
import jax
import jax.numpy as jnp

import random
from functools import partial


cv2.namedWindow("window", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("window", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

@partial(jit, static_argnums=(2,))
def calc_forces_array(distances , forces, num_particles):
    beta = 0.3
    less_than_beta = jax.lax.stop_gradient(distances < jnp.ones((num_particles,num_particles)) * beta)
    forces = jax.lax.stop_gradient(((distances / beta - 1) * less_than_beta) + (
                (forces * (1 - jnp.abs(2 * distances - 1 - beta) / (1 - beta))) * ~less_than_beta))
    #forces = forces * ~np.eye(forces.shape[0], dtype=bool)
    return forces


def main():

    dt = 0.02
    num_particles = 6000
    num_types = 5
    r = 30
    X =1080
    Y = 1920
    colour_dict = {0: (255,0,0), 1: (0,255,0),2:(0,0,255), 3:(155,0,155), 4:(0,155,155)}
    window = np.zeros((X,Y,3))

    particle_types = [np.random.randint(0,num_types) for _ in range(num_particles)]
    particle_pos_x = np.asarray([np.random.randint(5,X-5) for _ in range(num_particles)])
    particle_pos_y = np.asarray([np.random.randint(5, Y - 5) for _ in range(num_particles)])
    p_v_x = jax.lax.stop_gradient(jnp.asarray([(random.random() -0.5)*2 for _ in range(num_particles)]))
    p_v_y = jax.lax.stop_gradient(jnp.asarray([(random.random()-0.5)*2 for _ in range(num_particles)]))
    forces = [[(np.random.rand()- 0.5) *2 for _ in range(num_types)] for _ in range(num_types)]
    friction_hl = 0.02
    friction_factor = math.pow(0.5, dt/ friction_hl)

    co_forces = jax.lax.stop_gradient(jnp.asarray([[forces[particle_types[i]][particle_types[j]] for i in range(num_particles)] for j in range(num_particles)]))



    while True:

        window[:,:,:] = 0
        pos_array = jax.lax.stop_gradient(jnp.tile(jnp.asarray([particle_pos_x, particle_pos_y]), (num_particles,1,1)))

        pos_array = jax.lax.stop_gradient(pos_array.swapaxes(2,1))
        pos_array_T = jax.lax.stop_gradient(jnp.transpose(pos_array, (1,0,2)))
        co_dist = jax.lax.stop_gradient(jnp.linalg.norm(jax.lax.stop_gradient(pos_array_T - pos_array), axis=-1))
        dxy = jax.lax.stop_gradient(pos_array_T - pos_array)
        forces_arr = calc_forces_array(co_dist/r, co_forces, num_particles)

        at_zero = jax.lax.stop_gradient(co_dist == jnp.zeros((num_particles,num_particles)))
        less_r = jax.lax.stop_gradient(co_dist > jnp.ones((num_particles,num_particles))*r)
        forces_arr = jax.lax.stop_gradient(forces_arr * ~ at_zero)
        forces_arr = jax.lax.stop_gradient(forces_arr * ~ less_r)

        co_dist = jax.lax.stop_gradient((co_dist * ~ at_zero) + at_zero)

        tot_forces_arr = jax.lax.stop_gradient(jnp.sum(dxy/co_dist[:,:,None] * forces_arr[:,:,None], axis=0))

        tot_forces_arr *= r * 100

        p_v_x *= friction_factor
        p_v_y *= friction_factor

        p_v_x += tot_forces_arr[:, 0] * dt
        p_v_y += tot_forces_arr[:, 1] * dt


        for i in range(num_particles):

            cv2.circle(window, (int(particle_pos_y[i]), int(particle_pos_x[i])), 3, colour_dict[particle_types[i]],
                       -1)


        particle_pos_x = np.array(particle_pos_x + p_v_x * dt) % X
        particle_pos_y = np.array(particle_pos_y + p_v_y * dt) % Y

        cv2.imshow("window", window)
        cv2.waitKey(1)


if __name__ == '__main__':
    main()
