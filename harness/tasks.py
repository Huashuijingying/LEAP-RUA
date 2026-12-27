"""Task table: bddl, manipulated body, target body, table height."""
import os

ROOT = os.path.abspath(os.path.join(
    os.environ.get('LIBERO_PRO_ROOT', os.path.join('scratch', 'LIBERO-PRO')),
    'libero', 'libero', 'bddl_files'))

TASKS = {
    'cream_cheese_in_bowl': dict(
        bddl='libero_goal/put_the_cream_cheese_in_the_bowl.bddl',
        obj='cream_cheese_1_main', tgt='akita_black_bowl_1_main', table=0.9,
        instruction='put the cream cheese in the bowl'),
    'butter_in_basket': dict(
        bddl='libero_object/pick_up_the_butter_and_place_it_in_the_basket.bddl',
        obj='butter_1_main', tgt='basket_1_main', table=0.0,
        instruction='pick up the butter and place it in the basket'),
    'cream_cheese_in_basket': dict(
        bddl='libero_object/pick_up_the_cream_cheese_and_place_it_in_the_basket.bddl',
        obj='cream_cheese_1_main', tgt='basket_1_main', table=0.0,
        instruction='pick up the cream cheese and place it in the basket'),
    'milk_in_basket': dict(
        bddl='libero_object/pick_up_the_milk_and_place_it_in_the_basket.bddl',
        obj='milk_1_main', tgt='basket_1_main', table=0.0,
        instruction='pick up the milk and place it in the basket'),
    'ketchup_in_basket': dict(
        bddl='libero_object/pick_up_the_ketchup_and_place_it_in_the_basket.bddl',
        obj='ketchup_1_main', tgt='basket_1_main', table=0.0,
        instruction='pick up the ketchup and place it in the basket'),
}


def path(name):
    return os.path.join(ROOT, TASKS[name]['bddl'])
